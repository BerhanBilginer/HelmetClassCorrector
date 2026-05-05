"""
HelmetClassifierNet v5 — inference-only module.

Architecture:
  EfficientNet-B0 backbone + CBAM + Center-Guided FPN + EdgeTexture Branch
  (128 FPN + 64 edge) = 192 → 128 → 64 → 2
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
from torchvision.ops import deform_conv2d
from PIL import Image
import numpy as np
from pathlib import Path

from src.utils.image_ops import AspectRatioPadResize


DEFAULT_CENTER_GUIDANCE_SIGMA_X  = 0.50
DEFAULT_CENTER_GUIDANCE_SIGMA_Y  = 0.42
DEFAULT_CENTER_GUIDANCE_CENTER_X = 0.0
DEFAULT_CENTER_GUIDANCE_CENTER_Y = -0.18

DEFAULT_HELMET_FOCUS_SIGMA_X     = 0.40
DEFAULT_HELMET_FOCUS_SIGMA_Y     = 0.24
DEFAULT_HELMET_FOCUS_CENTER_X    = 0.0
DEFAULT_HELMET_FOCUS_CENTER_Y    = -0.30
DEFAULT_HELMET_FOCUS_OUTSIDE_PENALTY = 0.15


def resolve_guidance_config(
    legacy_sigma=None,
    sigma_x=None,
    sigma_y=None,
    center_x=None,
    center_y=None,
    *,
    default_sigma_x=DEFAULT_CENTER_GUIDANCE_SIGMA_X,
    default_sigma_y=DEFAULT_CENTER_GUIDANCE_SIGMA_Y,
    default_center_x=DEFAULT_CENTER_GUIDANCE_CENTER_X,
    default_center_y=DEFAULT_CENTER_GUIDANCE_CENTER_Y,
):
    if sigma_x is None:
        sigma_x = legacy_sigma if legacy_sigma is not None else default_sigma_x
    if sigma_y is None:
        sigma_y = legacy_sigma if legacy_sigma is not None else default_sigma_y
    if center_x is None:
        center_x = default_center_x
    if center_y is None:
        center_y = default_center_y
    return float(sigma_x), float(sigma_y), float(center_x), float(center_y)


def legacy_guidance_sigma(sigma_x, sigma_y):
    return float((float(sigma_x) + float(sigma_y)) / 2.0)


def build_center_prior(height, width, device, dtype,
                       sigma_x=0.6, sigma_y=0.6, center_x=0.0, center_y=0.0):
    ys = torch.linspace(-1.0, 1.0, steps=height, device=device, dtype=dtype).view(1, 1, height, 1)
    xs = torch.linspace(-1.0, 1.0, steps=width,  device=device, dtype=dtype).view(1, 1, 1, width)
    sigma_x = max(float(sigma_x), 1e-3)
    sigma_y = max(float(sigma_y), 1e-3)
    return torch.exp(
        -0.5 * (((xs - float(center_x)) / sigma_x) ** 2
              + ((ys - float(center_y)) / sigma_y) ** 2)
    )


# ── Attention ────────────────────────────────────────────────────────────────

class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        reduced = max(4, channels // reduction)
        self.shared_mlp = nn.Sequential(
            nn.Linear(channels, reduced, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(reduced, channels, bias=False),
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        avg_pool = F.adaptive_avg_pool2d(x, 1).view(b, c)
        max_pool = F.adaptive_max_pool2d(x, 1).view(b, c)
        attention = torch.sigmoid(self.shared_mlp(avg_pool) + self.shared_mlp(max_pool))
        return x * attention.view(b, c, 1, 1)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size,
                              padding=kernel_size // 2, bias=False)

    def forward(self, x):
        avg_out = x.mean(dim=1, keepdim=True)
        max_out = x.max(dim=1, keepdim=True)[0]
        attention = torch.sigmoid(self.conv(torch.cat([avg_out, max_out], dim=1)))
        return x * attention


class CBAM(nn.Module):
    def __init__(self, channels, reduction=16, spatial_kernel=7):
        super().__init__()
        self.channel_att = ChannelAttention(channels, reduction)
        self.spatial_att = SpatialAttention(spatial_kernel)

    def forward(self, x):
        x = self.channel_att(x)
        x = self.spatial_att(x)
        return x


class CenterPriorSpatialGate(nn.Module):
    def __init__(self, strength=0.35, sigma_x=0.6, sigma_y=0.6, center_x=0.0, center_y=0.0):
        super().__init__()
        self.strength = float(strength)
        self.sigma_x  = float(sigma_x)
        self.sigma_y  = float(sigma_y)
        self.center_x = float(center_x)
        self.center_y = float(center_y)

    def forward(self, x):
        prior = build_center_prior(
            x.shape[2], x.shape[3], x.device, x.dtype,
            sigma_x=self.sigma_x, sigma_y=self.sigma_y,
            center_x=self.center_x, center_y=self.center_y,
        )
        prior = prior / prior.mean(dim=(2, 3), keepdim=True).clamp_min(1e-6)
        gain = 1.0 + self.strength * (prior - 1.0)
        return x * gain


# ── Deformable Conv ───────────────────────────────────────────────────────────

class DeformableConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, bias=False):
        super().__init__()
        self.kernel_size = kernel_size
        self.padding = padding
        self.offset_conv = nn.Conv2d(in_channels, 2 * kernel_size * kernel_size,
                                     kernel_size=kernel_size, padding=padding, bias=True)
        nn.init.zeros_(self.offset_conv.weight)
        nn.init.zeros_(self.offset_conv.bias)
        self.mask_conv = nn.Conv2d(in_channels, kernel_size * kernel_size,
                                   kernel_size=kernel_size, padding=padding, bias=True)
        nn.init.zeros_(self.mask_conv.weight)
        nn.init.constant_(self.mask_conv.bias, 0.5)
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels, kernel_size, kernel_size))
        nn.init.kaiming_uniform_(self.weight)
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None

    def forward(self, x):
        offset = self.offset_conv(x)
        mask   = torch.sigmoid(self.mask_conv(x))
        return deform_conv2d(x, offset, self.weight, bias=self.bias,
                             padding=self.padding, mask=mask)


# ── Pooling ───────────────────────────────────────────────────────────────────

class AdaptiveFeaturePooling(nn.Module):
    def __init__(self, feature_dim=128, num_scales=3):
        super().__init__()
        self.num_scales = num_scales
        self.attention = nn.Sequential(
            nn.Linear(feature_dim * num_scales, feature_dim),
            nn.ReLU(inplace=True),
            nn.Linear(feature_dim, num_scales),
            nn.Softmax(dim=1),
        )

    def forward(self, features):
        stacked = torch.stack(features, dim=1)
        concat  = stacked.view(stacked.size(0), -1)
        weights = self.attention(concat).unsqueeze(2)
        return (stacked * weights).sum(dim=1)


class CenterWeightedPooling(nn.Module):
    def __init__(self, sigma_x=0.6, sigma_y=0.6, center_x=0.0, center_y=0.0):
        super().__init__()
        self.sigma_x  = float(sigma_x)
        self.sigma_y  = float(sigma_y)
        self.center_x = float(center_x)
        self.center_y = float(center_y)

    def forward(self, x):
        weights = build_center_prior(
            x.shape[2], x.shape[3], x.device, x.dtype,
            sigma_x=self.sigma_x, sigma_y=self.sigma_y,
            center_x=self.center_x, center_y=self.center_y,
        )
        weights = weights / weights.sum(dim=(2, 3), keepdim=True).clamp_min(1e-6)
        return (x * weights).sum(dim=(2, 3))


# ── Side branch ───────────────────────────────────────────────────────────────

class EdgeTextureBranch(nn.Module):
    """Grayscale + Sobel edges → 64-dim texture feature (colour-agnostic)."""
    def __init__(self, out_dim=64):
        super().__init__()
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
                                dtype=torch.float32).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
                                dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer('sobel_x', sobel_x)
        self.register_buffer('sobel_y', sobel_y)
        self.register_buffer('denorm_mean',
                             torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('denorm_std',
                             torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.AvgPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.AvgPool2d(2),
            nn.Conv2d(32, out_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_dim),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )

    def forward(self, x):
        x_raw  = x * self.denorm_std + self.denorm_mean
        gray   = 0.299 * x_raw[:, 0:1] + 0.587 * x_raw[:, 1:2] + 0.114 * x_raw[:, 2:3]
        edge_x = F.conv2d(gray, self.sobel_x, padding=1)
        edge_y = F.conv2d(gray, self.sobel_y, padding=1)
        return self.features(torch.cat([gray, edge_x, edge_y], dim=1)).view(x.size(0), -1)


# ── Network ───────────────────────────────────────────────────────────────────

class HelmetClassifierNet(nn.Module):
    """
    EfficientNet-B0 + CBAM + FPN + EdgeTexture Branch → 2-class classifier.
    Input: 224×224 or 384×384 RGB.
    """
    def __init__(
        self,
        num_classes=2,
        pretrained=True,
        branch_type='edge_texture',
        center_guidance=False,
        center_guidance_strength=0.35,
        center_guidance_sigma_x=DEFAULT_CENTER_GUIDANCE_SIGMA_X,
        center_guidance_sigma_y=DEFAULT_CENTER_GUIDANCE_SIGMA_Y,
        center_guidance_center_x=DEFAULT_CENTER_GUIDANCE_CENTER_X,
        center_guidance_center_y=DEFAULT_CENTER_GUIDANCE_CENTER_Y,
    ):
        super().__init__()
        self.branch_type    = branch_type
        self.center_guidance = center_guidance

        weights  = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = efficientnet_b0(weights=weights)

        self.stage1 = backbone.features[:4]
        self.stage2 = backbone.features[4:6]
        self.stage3 = backbone.features[6:]

        self.cbam1 = CBAM(40,   reduction=8)
        self.cbam2 = CBAM(112,  reduction=16)
        self.cbam3 = CBAM(1280, reduction=16)

        self.lateral3 = nn.Conv2d(1280, 128, kernel_size=1, bias=False)
        self.lateral2 = nn.Conv2d(112,  128, kernel_size=1, bias=False)
        self.lateral1 = nn.Conv2d(40,   128, kernel_size=1, bias=False)

        self.smooth2 = DeformableConv2d(128, 128)
        self.smooth1 = DeformableConv2d(128, 128)

        gate_kwargs = dict(
            strength=center_guidance_strength,
            sigma_x=center_guidance_sigma_x,
            sigma_y=center_guidance_sigma_y,
            center_x=center_guidance_center_x,
            center_y=center_guidance_center_y,
        )
        self.center_guide_p5 = CenterPriorSpatialGate(**gate_kwargs)
        self.center_guide_p4 = CenterPriorSpatialGate(**gate_kwargs)
        self.center_guide_p3 = CenterPriorSpatialGate(**gate_kwargs)

        self.fpn_cbam3 = CBAM(128, reduction=8)
        self.fpn_cbam2 = CBAM(128, reduction=8)
        self.fpn_cbam1 = CBAM(128, reduction=8)

        if branch_type == 'edge_texture':
            self.side_branch = EdgeTextureBranch(out_dim=64)
        else:
            self.side_branch = nn.Sequential(
                nn.Conv2d(3, 16, kernel_size=1), nn.ReLU(inplace=True), nn.AvgPool2d(2),
                nn.Conv2d(16, 32, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.AvgPool2d(2),
                nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.AdaptiveAvgPool2d(1),
            )

        self.adaptive_pooling = AdaptiveFeaturePooling(feature_dim=128, num_scales=3)
        self.center_pool = CenterWeightedPooling(
            sigma_x=center_guidance_sigma_x,
            sigma_y=center_guidance_sigma_y,
            center_x=center_guidance_center_x,
            center_y=center_guidance_center_y,
        )

        self.classifier = nn.Sequential(
            nn.Linear(128 + 64, 128), nn.BatchNorm1d(128), nn.ReLU(inplace=True), nn.Dropout(0.3),
            nn.Linear(128, 64),       nn.BatchNorm1d(64),  nn.ReLU(inplace=True), nn.Dropout(0.2),
            nn.Linear(64, num_classes),
        )

        self._gradcam_activations = None
        self._gradcam_gradients   = None

    def register_gradcam_hooks(self, target_layer=None):
        if target_layer is None:
            target_layer = self.fpn_cbam3
        h1 = target_layer.register_forward_hook(
            lambda m, i, o: setattr(self, '_gradcam_activations', o))
        h2 = target_layer.register_full_backward_hook(
            lambda m, gi, go: setattr(self, '_gradcam_gradients', go[0]))
        return [h1, h2]

    def freeze_backbone(self):
        for stage in [self.stage1, self.stage2, self.stage3]:
            for p in stage.parameters():
                p.requires_grad = False

    def unfreeze_backbone(self):
        for stage in [self.stage1, self.stage2, self.stage3]:
            for p in stage.parameters():
                p.requires_grad = True

    def forward(self, x, return_aux=False):
        side_feat = self.side_branch(x) if self.branch_type == 'edge_texture' \
                    else self.side_branch(x).view(x.size(0), -1)

        c3 = self.cbam1(self.stage1(x))
        c4 = self.cbam2(self.stage2(c3))
        c5 = self.cbam3(self.stage3(c4))

        p5 = self.lateral3(c5)
        p4 = self.smooth2(self.lateral2(c4) + F.interpolate(p5, size=c4.shape[2:], mode='nearest'))
        p3 = self.smooth1(self.lateral1(c3) + F.interpolate(p4, size=c3.shape[2:], mode='nearest'))

        if self.center_guidance:
            p5 = self.fpn_cbam3(self.center_guide_p5(p5))
            p4 = self.fpn_cbam2(self.center_guide_p4(p4))
            p3 = self.fpn_cbam1(self.center_guide_p3(p3))
            p5_pool = self.center_pool(p5)
            p4_pool = self.center_pool(p4)
            p3_pool = self.center_pool(p3)
        else:
            p5 = self.fpn_cbam3(p5)
            p4 = self.fpn_cbam2(p4)
            p3 = self.fpn_cbam1(p3)
            p5_pool = F.adaptive_avg_pool2d(p5, 1).view(x.size(0), -1)
            p4_pool = F.adaptive_avg_pool2d(p4, 1).view(x.size(0), -1)
            p3_pool = F.adaptive_avg_pool2d(p3, 1).view(x.size(0), -1)

        fpn_feat = self.adaptive_pooling([p3_pool, p4_pool, p5_pool])
        logits   = self.classifier(torch.cat([fpn_feat, side_feat], dim=1))

        if not return_aux:
            return logits
        return logits, {'fpn_maps': {'p3': p3, 'p4': p4, 'p5': p5}}


# ── Classifier wrapper ────────────────────────────────────────────────────────

class CNNClassifier:
    """Inference wrapper for HelmetClassifierNet v5."""

    def __init__(self, device=None):
        if device is None:
            try:
                self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            except Exception:
                self.device = torch.device('cpu')
        else:
            self.device = device if isinstance(device, torch.device) else torch.device(device)

        self.img_size          = 224
        self.branch_type       = 'edge_texture'
        self.center_guidance   = False
        self.center_guidance_strength  = 0.35
        self.center_guidance_sigma_x   = DEFAULT_CENTER_GUIDANCE_SIGMA_X
        self.center_guidance_sigma_y   = DEFAULT_CENTER_GUIDANCE_SIGMA_Y
        self.center_guidance_center_x  = DEFAULT_CENTER_GUIDANCE_CENTER_X
        self.center_guidance_center_y  = DEFAULT_CENTER_GUIDANCE_CENTER_Y
        self.center_guidance_sigma     = legacy_guidance_sigma(
            DEFAULT_CENTER_GUIDANCE_SIGMA_X, DEFAULT_CENTER_GUIDANCE_SIGMA_Y)

        self._build_model()
        self._configure_transforms()

    def _build_model(self):
        self.model = HelmetClassifierNet(
            num_classes=2,
            pretrained=False,
            branch_type=self.branch_type,
            center_guidance=self.center_guidance,
            center_guidance_strength=self.center_guidance_strength,
            center_guidance_sigma_x=self.center_guidance_sigma_x,
            center_guidance_sigma_y=self.center_guidance_sigma_y,
            center_guidance_center_x=self.center_guidance_center_x,
            center_guidance_center_y=self.center_guidance_center_y,
        ).to(self.device)

    def _normalize_transform(self):
        return transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                    std=[0.229, 0.224, 0.225])

    def _configure_transforms(self):
        s = self.img_size
        norm = self._normalize_transform()

        self.test_transform = transforms.Compose([
            AspectRatioPadResize(s),
            transforms.ToTensor(),
            norm,
        ])

        self._tta_transforms = [
            self.test_transform,
            transforms.Compose([AspectRatioPadResize(s),
                                 transforms.RandomHorizontalFlip(p=1.0),
                                 transforms.ToTensor(), norm]),
            transforms.Compose([AspectRatioPadResize(s, scale=0.95),
                                 transforms.ToTensor(), norm]),
            transforms.Compose([AspectRatioPadResize(s, scale=0.90),
                                 transforms.ToTensor(), norm]),
        ]

    def load(self, filepath):
        ckpt = torch.load(filepath, map_location=self.device, weights_only=False)

        self.branch_type              = ckpt.get('branch_type', 'color')
        self.img_size                 = ckpt.get('img_size', 224)
        self.center_guidance          = ckpt.get('center_guidance', False)
        self.center_guidance_strength = ckpt.get('center_guidance_strength', 0.35)

        has_shape = any(k in ckpt for k in ('center_guidance_sigma_x',
                                             'center_guidance_sigma_y',
                                             'center_guidance_center_x',
                                             'center_guidance_center_y'))
        (self.center_guidance_sigma_x,
         self.center_guidance_sigma_y, _, _) = resolve_guidance_config(
            legacy_sigma=ckpt.get('center_guidance_sigma'),
            sigma_x=ckpt.get('center_guidance_sigma_x'),
            sigma_y=ckpt.get('center_guidance_sigma_y'),
            center_x=0.0, center_y=0.0,
            default_sigma_x=DEFAULT_CENTER_GUIDANCE_SIGMA_X,
            default_sigma_y=DEFAULT_CENTER_GUIDANCE_SIGMA_Y,
            default_center_x=0.0, default_center_y=0.0,
        )
        self.center_guidance_center_x = ckpt.get('center_guidance_center_x', 0.0)
        self.center_guidance_center_y = ckpt.get(
            'center_guidance_center_y',
            DEFAULT_CENTER_GUIDANCE_CENTER_Y if has_shape else 0.0,
        )
        self.center_guidance_sigma = legacy_guidance_sigma(
            self.center_guidance_sigma_x, self.center_guidance_sigma_y)

        self._build_model()
        self._configure_transforms()

        state = {k.replace('color_branch.', 'side_branch.'): v
                 for k, v in ckpt['model_state_dict'].items()}
        self.model.load_state_dict(state, strict=False)

    def predict(self, image_input, return_proba=False):
        self.model.eval()
        if isinstance(image_input, (str, Path)):
            image = Image.open(image_input).convert('RGB')
        else:
            image = image_input

        tensor = self.test_transform(image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            output = self.model(tensor)
            probs  = torch.softmax(output, dim=1)[0]
            pred   = output.argmax(1).item()

        if return_proba:
            return {
                'prediction': pred,
                'confidence': float(probs[pred]),
                'probabilities': {'no_helmet': float(probs[0]), 'helmet': float(probs[1])},
            }
        return pred

    def predict_tta(self, image_input, return_proba=False):
        self.model.eval()
        if isinstance(image_input, (str, Path)):
            image = Image.open(image_input).convert('RGB')
        else:
            image = image_input

        all_probs = []
        for t in self._tta_transforms:
            tensor = t(image).unsqueeze(0).to(self.device)
            with torch.no_grad():
                all_probs.append(torch.softmax(self.model(tensor), dim=1))

        avg_probs = torch.stack(all_probs).mean(dim=0)[0]
        pred = avg_probs.argmax().item()

        if return_proba:
            return {
                'prediction': pred,
                'confidence': float(avg_probs[pred]),
                'probabilities': {'no_helmet': float(avg_probs[0]), 'helmet': float(avg_probs[1])},
                'tta_views': len(self._tta_transforms),
            }
        return pred

    def predict_batch(self, images, return_proba=False):
        self.model.eval()
        tensors = []
        for img in images:
            if isinstance(img, (str, Path)):
                img = Image.open(img).convert('RGB')
            tensors.append(self.test_transform(img))

        batch = torch.stack(tensors).to(self.device)
        with torch.no_grad():
            outputs = self.model(batch)
            probs   = torch.softmax(outputs, dim=1)
            preds   = outputs.argmax(1)

        if not return_proba:
            return [int(preds[i]) for i in range(len(images))]
        return [
            {'prediction': int(preds[i]),
             'confidence': float(probs[i][preds[i]]),
             'probabilities': {'no_helmet': float(probs[i][0]), 'helmet': float(probs[i][1])}}
            for i in range(len(images))
        ]
