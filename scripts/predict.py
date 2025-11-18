"""
predict.py
Unified inference script (PyTorch). Uses saved stage1 and stage2 model weights.

Usage:
    python scripts/predict.py --image path/to/img.jpg --stage1 models/stage1_hybrid.pth --stage2 models/stage2_hybrid.pth --gradcam
"""

import argparse
import cv2
import numpy as np
import torch
from torchvision import transforms
from model_builder import build_hybrid_model
from scripts.gradcam import GradCAM, get_last_conv_layer, overlay_heatmap_on_image

def preprocess_image_cv(img_path, size=224):
    img = cv2.imread(img_path)
    if img is None:
        raise ValueError("Cannot read image: " + img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (size, size))
    img = img.astype('float32') / 255.0
    # normalize using ImageNet stats
    mean = np.array([0.485,0.456,0.406])
    std = np.array([0.229,0.224,0.225])
    img = (img - mean) / std
    img = np.transpose(img, (2,0,1))
    return img

def load_model(path, num_classes, device):
    model = build_hybrid_model(num_classes=num_classes, pretrained=False, device=device)
    model.load_state_dict(torch.load(path, map_location=device))
    model.to(device)
    model.eval()
    return model

def predict(image_path, stage1_path, stage2_path=None, do_gradcam=False):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    img_np = preprocess_image_cv(image_path, size=224)
    tensor = torch.tensor(img_np).unsqueeze(0).to(device, dtype=torch.float32)

    stage1 = load_model(stage1_path, num_classes=2, device=device)
    with torch.no_grad():
        out1 = stage1(tensor)
        prob1 = torch.softmax(out1, dim=1).cpu().numpy()[0]
        idx1 = int(np.argmax(prob1))
    classes1 = ['normal', 'diabetic_retinopathy']
    result = {
        "stage1_prediction": classes1[idx1],
        "stage1_prob": float(prob1[idx1]),
        "is_DR": bool(idx1==1)
    }

    if idx1 == 1 and stage2_path is not None:
        stage2 = load_model(stage2_path, num_classes=5, device=device)
        with torch.no_grad():
            out2 = stage2(tensor)
            prob2 = torch.softmax(out2, dim=1).cpu().numpy()[0]
            idx2 = int(np.argmax(prob2))
        classes2 = ['normal','mild','moderate','severe','proliferative']
        result.update({"severity": classes2[idx2], "severity_prob": float(prob2[idx2])})
    else:
        result.update({"severity": None, "severity_prob": None})

    print(result)

    if do_gradcam:
        # compute gradcam on stage1 for example
        print("Computing Grad-CAM for Stage1")
        target_layer = get_last_conv_layer(stage1)
        gradcam = GradCAM(stage1, target_layer)
        heatmap = gradcam(tensor, class_idx=idx1)
        # recover original BGR image for overlay
        original = cv2.imread(image_path)
        overlay = overlay_heatmap_on_image(original, cv2.resize(heatmap, (original.shape[1], original.shape[0])))
        out_path = "results/plots/gradcam_overlay.png"
        cv2.imwrite(out_path, overlay)
        print("Saved Grad-CAM overlay to", out_path)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--stage1", required=True)
    parser.add_argument("--stage2", default=None)
    parser.add_argument("--gradcam", action='store_true')
    args = parser.parse_args()
    predict(args.image, args.stage1, args.stage2, args.gradcam)