"""
utils.py
Helper utilities: seeds, checkpoint saving, plotting.
"""

import os
import random
import numpy as np
import torch
import matplotlib.pyplot as plt

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    print("Seed set to", seed)

def save_checkpoint(model, optimizer, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    state = {'model_state': model.state_dict(),
             'optimizer_state': optimizer.state_dict()}
    torch.save(state['model_state'], path)  # saving weights only for simplicity

def plot_training_curves(history, out_path="results/plots/train.png"):
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.figure(figsize=(10,4))
    plt.subplot(1,2,1)
    plt.plot(history['train_loss'], label='train_loss')
    plt.plot(history['val_loss'], label='val_loss')
    plt.legend(); plt.title("Loss")
    plt.subplot(1,2,2)
    plt.plot(history['train_acc'], label='train_acc')
    plt.plot(history['val_acc'], label='val_acc')
    plt.legend(); plt.title("Accuracy")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()