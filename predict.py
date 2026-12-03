import json
from pathlib import Path
import albumentations as A
from albumentations.pytorch import ToTensorV2
import numpy as np
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
import torch
import torch.nn as nn
import torch.nn.functional as F

from model import SwinFusion

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

_EVAL_TFM = A.Compose([
    A.Resize(224, 224),
    A.Normalize(MEAN, STD),
    ToTensorV2(),
])


class _SwinGradCAMWrapper(nn.Module):
    def __init__(self, base_model: nn.Module, fixed_meta: torch.Tensor):
        super().__init__()
        self.base_model = base_model
        self.fixed_meta = fixed_meta

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base_model(x, self.fixed_meta.expand(x.size(0), -1))


def _reshape_transform(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.ndim == 4:
        return tensor.permute(0, 3, 1, 2).contiguous()
    if tensor.ndim == 3:
        b, seq_len, channels = tensor.shape
        h = w = int(seq_len ** 0.5)
        return tensor.reshape(b, h, w, channels).permute(0, 3, 1, 2).contiguous()
    raise ValueError(f"Unexpected tensor shape: {tensor.shape}")


class SwinPredictor:
    def __init__(self, weights_path: str, config_path: str, device: str = "cpu"):
        self.device = torch.device(device)
        with open(config_path, "r") as f:
            self.cfg = json.load(f)

        self.classes = self.cfg["classes"]
        self.sexes = self.cfg["sexes"]
        self.locs = self.cfg["locs"]
        self.age_median = float(self.cfg["age_median"])
        self.temperature = float(self.cfg.get("temperature", 1.0))
        n_meta = int(self.cfg["n_meta"])

        self.model = SwinFusion(n_meta=n_meta, n_classes=len(self.classes), pretrained=False)
        state = torch.load(weights_path, map_location=self.device)
        self.model.load_state_dict(state)
        self.model.to(self.device).eval()

    def encode_meta(self, age=None, sex: str = "unknown", localization: str = "unknown") -> torch.Tensor:
        age_val = self.age_median if age is None else float(age)
        if np.isnan(age_val):
            age_val = self.age_median
        s_clean = str(sex).lower() if sex is not None else "unknown"
        l_clean = str(localization) if localization is not None else "unknown"

        vec = [age_val / 100.0]
        vec += [1.0 if s_clean == s else 0.0 for s in self.sexes]
        vec += [1.0 if l_clean == l else 0.0 for l in self.locs]
        return torch.tensor(vec, dtype=torch.float32, device=self.device).unsqueeze(0)

    def predict(
        self,
        image_rgb: np.ndarray,
        age=None,
        sex: str = "unknown",
        localization: str = "unknown",
        with_heatmap: bool = False,
    ) -> dict:
        x = _EVAL_TFM(image=image_rgb)["image"].unsqueeze(0).to(self.device)
        m = self.encode_meta(age=age, sex=sex, localization=localization)

        with torch.no_grad():
            logits = self.model(x, m)
            probs = F.softmax(logits / self.temperature, dim=1)[0].cpu().numpy()

        top_idx = int(np.argmax(probs))
        result = {
            "probs": {cls_name: float(p) for cls_name, p in zip(self.classes, probs)},
            "top_class": self.classes[top_idx],
            "confidence": float(probs[top_idx]),
        }

        if with_heatmap:
            resized_rgb = np.array(Image.fromarray(image_rgb).resize((224, 224)))
            wrapped = _SwinGradCAMWrapper(self.model, m).eval()
            target_layer = self.model.backbone.layers[-1].blocks[-1].norm1
            cam = GradCAM(
                model=wrapped,
                target_layers=[target_layer],
                reshape_transform=_reshape_transform,
            )
            grayscale_cam = cam(
                input_tensor=x,
                targets=[ClassifierOutputTarget(top_idx)],
            )[0]
            result["heatmap"] = show_cam_on_image(
                resized_rgb.astype(np.float32) / 255.0,
                grayscale_cam,
                use_rgb=True,
            )

        return result


def load_predictor(
    weights_path: str = "swin_best.pt",
    config_path: str = "meta_config.json",
    device: str = "cpu",
) -> SwinPredictor:
    if not Path(weights_path).exists():
        raise FileNotFoundError(f"Weights file not found at {weights_path}")
    if not Path(config_path).exists():
        raise FileNotFoundError(f"Config file not found at {config_path}")
    return SwinPredictor(weights_path=weights_path, config_path=config_path, device=device)
