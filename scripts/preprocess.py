"""
preprocess.py
Apply multiple preprocessing methods: CLAHE (L-channel), bilateral filter, gamma correction,
normalization, and resize. Output saved into data/processed/<method>.

Run:
    python scripts/preprocess.py
"""

import os
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm

RAW_DIR = "data/raw"            # update if needed
OUT_ROOT = "data/processed"
TARGET_SIZE = (224, 224)        # final size to save in 'resized' folder

def ensure_dir(p):
    os.makedirs(p, exist_ok=True)

def apply_clahe_bgr(img, clipLimit=3.0, tileGridSize=(8,8)):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clipLimit, tileGridSize=tileGridSize)
    l2 = clahe.apply(l)
    lab2 = cv2.merge((l2, a, b))
    return cv2.cvtColor(lab2, cv2.COLOR_LAB2BGR)

def apply_bilateral(img, d=9, sigmaColor=75, sigmaSpace=75):
    return cv2.bilateralFilter(img, d, sigmaColor, sigmaSpace)

def adjust_gamma(img, gamma=1.2):
    invGamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** invGamma) * 255 for i in np.arange(256)]).astype("uint8")
    return cv2.LUT(img, table)

def normalize_img(img):
    # normalize to full range 0-255
    imgf = img.astype('float32')
    cv2.normalize(imgf, imgf, 0, 255, cv2.NORM_MINMAX)
    return imgf.astype('uint8')

def resize_img(img, size=TARGET_SIZE):
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA)

def process_image(path, out_root):
    img = cv2.imread(str(path))
    if img is None:
        return
    
    # Get the filename and the class folder name
    filename = os.path.basename(path)
    class_name = os.path.basename(os.path.dirname(path)) # e.g., "0 normal", "1 mild", "cataract"

    # apply CLAHE
    clahe_img = apply_clahe_bgr(img)
    # bilateral filter (on clahe image)
    bilat_img = apply_bilateral(clahe_img)
    # gamma correction
    gamma_img = adjust_gamma(bilat_img, gamma=1.2)
    # normalized
    norm_img = normalize_img(gamma_img)
    # resized
    resized_img = resize_img(norm_img, TARGET_SIZE)

    mapping = {
        "clahe": clahe_img,
        "bilateral": bilat_img,
        "gamma": gamma_img,
        "normalized": norm_img,
        "resized": resized_img
    }
    
    # Save processed images into subfolders
    for name, im in mapping.items():
        # e.g., "data/processed/clahe/0 normal"
        out_dir = os.path.join(out_root, name, class_name)
        ensure_dir(out_dir)
        out_path = os.path.join(out_dir, filename)
        cv2.imwrite(out_path, im)

def walk_raw_and_process():
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    image_paths = []
    # This will find all images in all subfolders of data/raw
    for root, dirs, files in os.walk(RAW_DIR):
        for f in files:
            if Path(f).suffix.lower() in exts:
                image_paths.append(os.path.join(root, f))
                
    print(f"Found {len(image_paths)} images in {RAW_DIR}")
    for p in tqdm(image_paths):
        process_image(p, OUT_ROOT)

if __name__ == "__main__":
    ensure_dir(OUT_ROOT)
    walk_raw_and_process()
    print("Preprocessing finished. Check data/processed/")