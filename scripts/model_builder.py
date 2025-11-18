"""
model_builder.py
Build Hybrid CNN in PyTorch: EfficientNet-B0 + ResNet50 feature fusion.
Returns a torch.nn.Module.
"""

import torch
import torch.nn as nn
import torchvision.models as models

class HybridNet(nn.Module):
    def __init__(self, num_classes=2, pretrained=True, dropout=0.5):
        super(HybridNet, self).__init__()
        # EfficientNet-B0
        try:
            eff = models.efficientnet_b0(pretrained=pretrained)
            self.eff_backbone = nn.Sequential(*list(eff.children())[:-2])  # till features
            eff_out_channels = 1280  # efficientnet_b0 features depth
        except Exception:
            # fallback to mobilenet_v2 if efficientnet unavailable
            mob = models.mobilenet_v2(pretrained=pretrained)
            self.eff_backbone = nn.Sequential(*list(mob.children())[:-1])
            eff_out_channels = 1280

        # ResNet50
        res = models.resnet50(pretrained=pretrained)
        self.res_backbone = nn.Sequential(*list(res.children())[:-2])  # remove avgpool+fc
        res_out_channels = 2048

        # Global pooling
        self.avgpool = nn.AdaptiveAvgPool2d((1,1))

        # Fusion classifier
        fused_dim = eff_out_channels + res_out_channels
        self.classifier = nn.Sequential(
            nn.Linear(fused_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        # EfficientNet branch expects same input; both backbones share input
        x_eff = self.eff_backbone(x)   # (B, eff_ch, h, w)
        x_eff = self.avgpool(x_eff)
        x_eff = x_eff.view(x_eff.size(0), -1)

        x_res = self.res_backbone(x)   # (B, res_ch, h, w)
        x_res = self.avgpool(x_res)
        x_res = x_res.view(x_res.size(0), -1)

        x_cat = torch.cat([x_eff, x_res], dim=1)
        out = self.classifier(x_cat)
        return out

def build_hybrid_model(num_classes=2, pretrained=True, device=None):
    model = HybridNet(num_classes=num_classes, pretrained=pretrained)
    if device is not None:
        model.to(device)
    return model