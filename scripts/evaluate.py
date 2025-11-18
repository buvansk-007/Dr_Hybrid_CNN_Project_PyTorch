"""
evaluate.py
Evaluate a saved model and produce confusion matrix and classification report.

Usage:
    python scripts/evaluate.py --stage 1 --model_path models/stage1_hybrid.pth --config config/config_stage1.yaml
"""

import argparse
import yaml
import os
import torch
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
from torchvision import transforms, datasets
from torch.utils.data import DataLoader
from model_builder import build_hybrid_model

def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)

def evaluate_model(model_path, cfg):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    transform = transforms.Compose([
        transforms.Resize((cfg['image_size'], cfg['image_size'])),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
    ])
    test_ds = datasets.ImageFolder(cfg['test_dir'], transform=transform)
    test_loader = DataLoader(test_ds, batch_size=cfg['batch_size'], shuffle=False, num_workers=4)

    model = build_hybrid_model(num_classes=cfg['num_classes'], pretrained=False, device=device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    all_preds = []
    all_labels = []
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            preds = outputs.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.numpy().tolist())

    labels_unique = list(test_ds.classes)
    report = classification_report(all_labels, all_preds, target_names=labels_unique)
    cm = confusion_matrix(all_labels, all_preds)
    print(report)

    os.makedirs("results/plots", exist_ok=True)
    plt.figure(figsize=(8,6))
    plt.imshow(cm, interpolation='nearest')
    plt.title("Confusion matrix")
    plt.colorbar()
    tick_marks = np.arange(len(labels_unique))
    plt.xticks(tick_marks, labels_unique, rotation=45)
    plt.yticks(tick_marks, labels_unique)
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.tight_layout()
    plt.savefig("results/plots/confusion_matrix.png")
    print("Saved confusion matrix to results/plots/confusion_matrix.png")

    os.makedirs("results/metrics", exist_ok=True)
    with open("results/metrics/classification_report.txt","w") as f:
        f.write(report)
    print("Saved classification report to results/metrics/classification_report.txt")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=int, default=1)
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    cfg_path = args.config or ("config/config_stage1.yaml" if args.stage==1 else "config/config_stage2.yaml")
    cfg = load_config(cfg_path)
    evaluate_model(args.model_path, cfg)