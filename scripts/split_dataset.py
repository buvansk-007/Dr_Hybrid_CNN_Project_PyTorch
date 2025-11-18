"""
split_dataset.py
Create STAGE1_SPLIT and STAGE2_SPLIT with stratified splitting.
Stage1: map all DR severity folders -> diabetic_retinopathy vs normal
Stage2: expects severity-labeled folders (0_normal,1_mild,...)

Usage:
    python scripts/split_dataset.py
"""

import os
import shutil
import random
from pathlib import Path
from sklearn.model_selection import train_test_split

random.seed(42)

PROCESSED_DIR = "data/processed/clahe"  # use CLAHE output for splitting
STAGE1_OUT = "STAGE1_SPLIT"
STAGE2_OUT = "STAGE2_SPLIT"

def ensure_clean(path):
    if os.path.exists(path):
        shutil.rmtree(path)
    os.makedirs(path, exist_ok=True)

def gather_files_by_folder(base_dir):
    entries = {}
    for folder in os.listdir(base_dir):
        folder_path = os.path.join(base_dir, folder)
        if os.path.isdir(folder_path):
            files = [str(p) for p in Path(folder_path).glob('*') if p.is_file()]
            entries[folder] = files
    return entries

def build_stage1_lists(processed_dir):
    """
    Map folders whose names contain 'normal' to normal.
    All other folders map to diabetic_retinopathy.
    """
    entries = gather_files_by_folder(processed_dir)
    normal_files = []
    dr_files = []
    for folder, files in entries.items():
        if 'normal' in folder.lower() or folder.strip().startswith('0'):
            normal_files.extend(files)
        else:
            dr_files.extend(files)
    return normal_files, dr_files

def split_and_copy(files, labels, out_root, split_name):
    # labels: list 0/1 same length
    for f, label in zip(files, labels):
        if label == 0:
            label_dir = "normal"
        else:
            label_dir = "diabetic_retinopathy"
        dest = os.path.join(out_root, split_name, label_dir)
        os.makedirs(dest, exist_ok=True)
        shutil.copy(f, dest)

def create_stage1_splits(processed_dir, out_root):
    normal_files, dr_files = build_stage1_lists(processed_dir)
    X = normal_files + dr_files
    y = [0]*len(normal_files) + [1]*len(dr_files)
    X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.15, stratify=y, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.1765, stratify=y_temp, random_state=42)
    for split_name, Xs, ys in [("train", X_train, y_train), ("val", X_val, y_val), ("test", X_test, y_test)]:
        for xi, yi in zip(Xs, ys):
            label_dir = "normal" if yi==0 else "diabetic_retinopathy"
            dest = os.path.join(out_root, split_name, label_dir)
            os.makedirs(dest, exist_ok=True)
            shutil.copy(xi, dest)
    print("Stage1 splits created in", out_root)

def main():
    ensure_clean(STAGE1_OUT)
    ensure_clean(STAGE2_OUT)  # keep empty to be filled by user for severity
    create_stage1_splits(PROCESSED_DIR, STAGE1_OUT)
    print("Done. Please prepare STAGE2_SPLIT manually (severity-labeled dataset).")

if __name__ == "__main__":
    main()