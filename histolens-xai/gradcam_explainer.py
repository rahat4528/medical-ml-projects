"""From-scratch Grad-CAM explainer with forward/backward hooks and randomization sanity check."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GradCAMExplainer:
    """Grad-CAM implemented with forward and backward hooks on the target conv block."""

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self._activations: Optional[torch.Tensor] = None
        self._gradients: Optional[torch.Tensor] = None

        self._fwd_handle = self.target_layer.register_forward_hook(self._forward_hook)
        self._bwd_handle = self.target_layer.register_full_backward_hook(self._backward_hook)

    def _forward_hook(
        self,
        _module: nn.Module,
        _inp: Tuple[torch.Tensor, ...],
        output: torch.Tensor,
    ) -> None:
        self._activations = output.detach()

    def _backward_hook(
        self,
        _module: nn.Module,
        _grad_in: Tuple[Optional[torch.Tensor], ...],
        grad_out: Tuple[Optional[torch.Tensor], ...],
    ) -> None:
        if grad_out[0] is not None:
            self._gradients = grad_out[0].detach()

    def remove_hooks(self) -> None:
        """Remove registered forward and backward hooks."""
        self._fwd_handle.remove()
        self._bwd_handle.remove()

    def __enter__(self) -> "GradCAMExplainer":
        return self

    def __exit__(self, *_args: object) -> None:
        self.remove_hooks()

    def generate(
        self,
        input_tensor: torch.Tensor,
        output_size: Tuple[int, int] = (96, 96),
    ) -> Tuple[np.ndarray, float]:
        """Compute normalized 96x96 Grad-CAM heatmap in [0, 1] and positive-class probability."""
        if input_tensor.ndim == 3:
            input_tensor = input_tensor.unsqueeze(0)

        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        logit = self.model(input_tensor).reshape(-1)[0]
        prob = float(torch.sigmoid(logit).item())
        logit.backward()

        assert self._activations is not None and self._gradients is not None
        weights = self._gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self._activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)

        cam_up = F.interpolate(cam, size=output_size, mode="bilinear", align_corners=False)
        cam_np = cam_up.squeeze().cpu().numpy().astype(np.float32)

        c_min, c_max = float(cam_np.min()), float(cam_np.max())
        if c_max - c_min > 1e-8:
            cam_np = (cam_np - c_min) / (c_max - c_min)
        else:
            cam_np = np.zeros(output_size, dtype=np.float32)

        return cam_np, prob


def compute_center_energy_share(cam: np.ndarray, box_size: int = 32) -> float:
    """Compute share of Grad-CAM energy inside the center `box_size x box_size` region."""
    h, w = cam.shape
    y0 = max(0, h // 2 - box_size // 2)
    y1 = min(h, y0 + box_size)
    x0 = max(0, w // 2 - box_size // 2)
    x1 = min(w, x0 + box_size)

    total = float(cam.sum())
    if total <= 1e-12:
        return 0.0
    center = float(cam[y0:y1, x0:x1].sum())
    return float(np.clip(center / total, 0.0, 1.0))


def sanity_check_randomization(
    model: nn.Module,
    target_layer: nn.Module,
    head_module: nn.Module,
    input_tensor: torch.Tensor,
) -> float:
    """Verify Grad-CAM changes when final layer weights are randomized; returns Pearson corr."""
    with GradCAMExplainer(model, target_layer) as explainer:
        cam_orig, _ = explainer.generate(input_tensor)

    saved_state = {k: v.clone() for k, v in head_module.state_dict().items()}
    try:
        for param in head_module.parameters():
            nn.init.normal_(param, mean=0.0, std=1.0)
        with GradCAMExplainer(model, target_layer) as explainer:
            cam_rand, _ = explainer.generate(input_tensor)
    finally:
        head_module.load_state_dict(saved_state)

    v1 = cam_orig.reshape(-1)
    v2 = cam_rand.reshape(-1)
    if np.std(v1) < 1e-8 or np.std(v2) < 1e-8:
        return 0.0
    corr = float(np.corrcoef(v1, v2)[0, 1])
    return corr
