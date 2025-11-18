"""
train_stage2.py
Train Stage-2 severity classifier (5 classes) in PyTorch.

Usage:
    python scripts/train_stage2.py --config config/config_stage2.yaml
"""

import os
import yaml
import argparse
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms, datasets
from torch.utils.data import DataLoader
from model_builder import build_hybrid_model
# --- ERROR 1 FIXED HERE ---
from utils import set_seed, save_checkpoint, plot_training_curves

def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)

def get_dataloaders(cfg):
    train_transform = transforms.Compose([
        transforms.Resize((cfg['image_size'], cfg['image_size'])),
        transforms.RandomRotation(10),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
    ])
    val_transform = transforms.Compose([
        transforms.Resize((cfg['image_size'], cfg['image_size'])),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
    ])
    train_ds = datasets.ImageFolder(cfg['train_dir'], transform=train_transform)
    val_ds = datasets.ImageFolder(cfg['val_dir'], transform=val_transform)
    train_loader = DataLoader(train_ds, batch_size=cfg['batch_size'], shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=cfg['batch_size'], shuffle=False, num_workers=4, pin_memory=True)
    return train_loader, val_loader, train_ds.classes

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    for images, labels in tqdm(loader, desc="Train batch"):
        images = images.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    return running_loss / total, correct / total

def validate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in tqdm(loader, desc="Val batch"):
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            running_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return running_loss / total, correct / total

def main(config_path):
    cfg = load_config(config_path)
    set_seed(cfg.get('seed', 42))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, val_loader, class_names = get_dataloaders(cfg)
    print(f"Stage 2 Classes: {class_names}")

    model = build_hybrid_model(num_classes=cfg['num_classes'], pretrained=True, device=device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=cfg['learning_rate'])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=4)

    freeze_epochs = cfg.get('freeze_backbone_epochs', 0)
    if freeze_epochs > 0:
        for name, param in model.named_parameters():
            if 'classifier' not in name:
                param.requires_grad = False
        print(f"Freezing backbones for {freeze_epochs} epochs.")

    best_val_loss = float('inf')
    history = {'train_loss':[], 'train_acc':[], 'val_loss':[], 'val_acc':[]}

    for epoch in range(cfg['epochs']):
        print(f"Epoch {epoch+1}/{cfg['epochs']}")
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        print(f"Train loss: {train_loss:.4f}, acc: {train_acc:.4f} | Val loss: {val_loss:.4f}, acc: {val_acc:.4f}")

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)

        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(model, optimizer, cfg['model_save_path'])
            print("Saved best model to", cfg['model_save_path'])

        if epoch+1 == freeze_epochs:
            print("Unfreezing all parameters, lowered lr for fine-tuning.")
            for param in model.parameters():
                param.requires_grad = True
            # Re-initialize optimizer to include all parameters, often with a lower LR
            optimizer = optim.Adam(model.parameters(), lr=cfg['learning_rate'] * 0.1)
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=4)


    plot_training_curves(history, out_path="results/plots/stage2_training.png")
    print("Training finished.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/config_stage2.yaml")
    args = parser.parse_args()
    main(args.config)