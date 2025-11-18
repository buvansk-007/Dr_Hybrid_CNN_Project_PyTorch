"""
gradcam.py
Simple PyTorch Grad-CAM implementation for the HybridNet.
Usage: from scripts.gradcam import gradcam_for_model
"""

import torch
import torch.nn.functional as F
import numpy as np
import cv2

def get_last_conv_layer(model):
    for module in reversed(list(model.modules())):
        if isinstance(module, torch.nn.Conv2d):
            return module
    return None

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.model.eval()
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, inp, out):
            self.activations = out.detach()
        def backward_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0].detach()
        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def __call__(self, input_tensor, class_idx=None):
        """
        input_tensor: torch tensor (1, C, H, W) normalized same as training
        class_idx: which class index to visualize
        returns: heatmap (H, W)
        """
        output = self.model(input_tensor)
        if class_idx is None:
            class_idx = output.argmax(dim=1).item()
        loss = output[0, class_idx]
        self.model.zero_grad()
        loss.backward(retain_graph=True)

        grads = self.gradients  # (B, C, H, W)
        activations = self.activations  # (B, C, H, W)
        weights = grads.mean(dim=(2,3), keepdim=True)  # global avg pool over H,W
        weighted = (weights * activations).sum(dim=1, keepdim=True)  # (B,1,H,W)
        heatmap = F.relu(weighted)
        heatmap = torch.squeeze(heatmap).cpu().numpy()
        heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-9)
        return heatmap

def overlay_heatmap_on_image(img_bgr, heatmap, alpha=0.4):
    """
    img_bgr: uint8 OpenCV BGR image (H,W,3)
    heatmap: normalized (H,W) 0-1 float
    """
    heatmap_uint8 = np.uint8(255 * heatmap)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(img_bgr, 1-alpha, heatmap_color, alpha, 0)
    return overlay