"""Grad-CAM++ visual explainability and Insertion/Deletion AUC faithfulness metrics."""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F


class GradCAMPlusPlus:
    """Hook-based Grad-CAM++ supporting both (B, C, H, W) and (B, H, W, C) feature maps."""

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None

        self._fwd_handle = target_layer.register_forward_hook(self._forward_hook)
        self._bwd_handle = target_layer.register_full_backward_hook(self._backward_hook)

    def _forward_hook(self, _module: nn.Module, _inp: tuple, output: torch.Tensor) -> None:
        self.activations = output.detach()

    def _backward_hook(self, _module: nn.Module, _grad_inp: tuple, grad_out: tuple) -> None:
        self.gradients = grad_out[0].detach()

    def remove_hooks(self) -> None:
        self._fwd_handle.remove()
        self._bwd_handle.remove()

    @staticmethod
    def _to_bchw(tensor: torch.Tensor) -> torch.Tensor:
        """Convert (B, H, W, C) Swin/ConvNeXt layouts to (B, C, H, W) if needed."""
        if tensor.ndim != 4:
            raise ValueError(f"Expected 4D spatial tensor for Grad-CAM++, got shape {tuple(tensor.shape)}")
        # Heuristic: in Swin-Tiny final stage, H=W=7 and C=768, so H==W and C > H
        _, d1, d2, d3 = tensor.shape
        if d1 == d2 and d3 > d1:
            return tensor.permute(0, 3, 1, 2).contiguous()
        return tensor

    def generate(
        self,
        image_tensor: torch.Tensor,
        meta_tensor: torch.Tensor | None = None,
        target_class: int | None = None,
    ) -> tuple[np.ndarray, int]:
        """Compute normalized (H, W) Grad-CAM++ heatmap in [0, 1] for a single image (1, 3, H, W)."""
        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        logits = self.model(image_tensor, meta_tensor)
        if target_class is None:
            target_class = int(logits.argmax(dim=-1).item())

        score = logits[0, target_class]
        score.backward()

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM++ hooks did not capture activations or gradients.")

        acts = self._to_bchw(self.activations)[0]  # (C, h, w)
        grads = self._to_bchw(self.gradients)[0]  # (C, h, w)

        grads_sq = grads.pow(2)
        grads_cu = grads.pow(3)
        sum_acts = (acts * grads_cu).sum(dim=(1, 2), keepdim=True)
        denom = 2.0 * grads_sq + sum_acts + 1e-8
        alpha = grads_sq / denom
        weights = (alpha * F.relu(grads)).sum(dim=(1, 2))  # (C,)

        cam = (weights.view(-1, 1, 1) * acts).sum(dim=0)
        cam = F.relu(cam)

        h_out, w_out = image_tensor.shape[-2], image_tensor.shape[-1]
        cam_resized = F.interpolate(
            cam.unsqueeze(0).unsqueeze(0),
            size=(h_out, w_out),
            mode="bilinear",
            align_corners=False,
        )[0, 0]

        cam_np = cam_resized.cpu().numpy()
        cam_min, cam_max = cam_np.min(), cam_np.max()
        if cam_max - cam_min > 1e-8:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = np.zeros_like(cam_np, dtype=np.float32)

        return cam_np.astype(np.float32), target_class


def overlay_heatmap(pil_image: Image.Image, cam_2d: np.ndarray, alpha: float = 0.45) -> Image.Image:
    """Overlay a [0, 1] 2D Grad-CAM++ heatmap onto a PIL RGB image."""
    img_rgb = np.array(pil_image.convert("RGB"))
    h, w = img_rgb.shape[:2]
    cam_resized = cv2.resize(cam_2d, (w, h), interpolation=cv2.INTER_LINEAR)
    heatmap_uint8 = np.uint8(np.clip(cam_resized, 0.0, 1.0) * 255)
    heatmap_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_INFERNO)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
    blended = np.uint8((1.0 - alpha) * img_rgb + alpha * heatmap_rgb)
    return Image.fromarray(blended)


@torch.no_grad()
def insertion_deletion_auc(
    model: nn.Module,
    image_tensor: torch.Tensor,
    meta_tensor: torch.Tensor | None,
    cam_2d: np.ndarray,
    target_class: int,
    steps: int = 10,
) -> dict[str, float]:
    """Compute Insertion AUC (higher is better) and Deletion AUC (lower is better)."""
    model.eval()
    device = image_tensor.device
    _, _, h, w = image_tensor.shape
    flat_cam = cam_2d.reshape(-1)
    order = np.argsort(-flat_cam)  # most salient pixels first
    total_pixels = h * w

    baseline = torch.zeros_like(image_tensor, device=device)
    ins_scores: list[float] = []
    del_scores: list[float] = []

    for s in range(steps + 1):
        k = int(round((s / steps) * total_pixels))
        mask_flat = np.zeros(total_pixels, dtype=np.float32)
        if k > 0:
            mask_flat[order[:k]] = 1.0
        mask = torch.from_numpy(mask_flat.reshape(1, 1, h, w)).to(device)

        ins_img = image_tensor * mask + baseline * (1.0 - mask)
        del_img = image_tensor * (1.0 - mask) + baseline * mask

        ins_prob = F.softmax(model(ins_img, meta_tensor), dim=-1)[0, target_class].item()
        del_prob = F.softmax(model(del_img, meta_tensor), dim=-1)[0, target_class].item()
        ins_scores.append(ins_prob)
        del_scores.append(del_prob)

    x_axis = np.linspace(0.0, 1.0, steps + 1)
    ins_auc = float(np.trapezoid(ins_scores, x_axis))
    del_auc = float(np.trapezoid(del_scores, x_axis))
    return {"insertion_auc": ins_auc, "deletion_auc": del_auc}
