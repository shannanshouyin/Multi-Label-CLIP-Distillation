from pathlib import Path
from typing import Dict, Iterable, List, Optional

import open_clip
import torch
import torch.nn as nn
import torch.nn.functional as F


DEFAULT_PROMPTS: Dict[str, Dict[str, str]] = {
    "door": {
        "positive": "a photo containing a door",
        "negative": "a photo without a door",
    },
    "table": {
        "positive": "a photo containing a table",
        "negative": "a photo without a table",
    },
    "chair": {
        "positive": "a photo containing a chair",
        "negative": "a photo without a chair",
    },
    "shelf": {
        "positive": "a photo containing a shelf",
        "negative": "a photo without a shelf",
    },
}


class CLIPTeacher(nn.Module):
    def __init__(
        self,
        labels: Iterable[str],
        model_name: str = "ViT-B-32",
        pretrained: str = "laion2b_s34b_b79k",
        checkpoint_path: Optional[str] = None,
        device: str | torch.device = "cuda",
    ) -> None:
        super().__init__()
        self.labels = list(labels)
        self.device = torch.device(device)
        self.checkpoint_path = checkpoint_path
        try:
            if checkpoint_path:
                checkpoint = Path(checkpoint_path).expanduser()
                if not checkpoint.exists():
                    raise FileNotFoundError(f"CLIP checkpoint not found: {checkpoint}")
                self.model, _, self.preprocess = open_clip.create_model_and_transforms(
                    model_name,
                    pretrained=None,
                    device=self.device,
                )
                load_clip_checkpoint(self.model, str(checkpoint), map_location=self.device)
            else:
                self.model, _, self.preprocess = open_clip.create_model_and_transforms(
                    model_name,
                    pretrained=pretrained,
                    device=self.device,
                )
        except Exception as exc:
            raise RuntimeError(
                "Failed to load CLIP weights. If the download uses a proxy, make sure "
                "HTTP_PROXY/HTTPS_PROXY/ALL_PROXY use a supported scheme such as "
                "'http://' or 'socks5://'. The unsupported form 'socks://' can break "
                "Hugging Face downloads through httpx. You can also set "
                "`clip_checkpoint` in configs/config.yaml to a manually downloaded "
                "open_clip_pytorch_model.bin file."
            ) from exc
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.register_buffer("text_features", self._encode_text_prompts(), persistent=False)

    @torch.no_grad()
    def _encode_text_prompts(self) -> torch.Tensor:
        features: List[torch.Tensor] = []
        for label in self.labels:
            prompts = DEFAULT_PROMPTS.get(
                label,
                {
                    "positive": f"a photo containing a {label}",
                    "negative": f"a photo without a {label}",
                },
            )
            texts = [prompts["positive"], prompts["negative"]]
            tokens = self.tokenizer(texts).to(self.device)
            text_features = self.model.encode_text(tokens)
            text_features = F.normalize(text_features, dim=-1)
            features.append(text_features)
        return torch.stack(features, dim=0)

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        images = images.to(self.device)
        image_features = self.model.encode_image(images)
        image_features = F.normalize(image_features, dim=-1)
        logit_scale = self.model.logit_scale.exp()

        probs = []
        for class_idx in range(len(self.labels)):
            logits = logit_scale * image_features @ self.text_features[class_idx].T
            class_probs = logits.softmax(dim=-1)[:, 0]
            probs.append(class_probs)
        return torch.stack(probs, dim=1)


def load_clip_checkpoint(model: nn.Module, checkpoint_path: str, map_location=None) -> None:
    try:
        open_clip.load_checkpoint(model, checkpoint_path)
        return
    except Exception:
        checkpoint = torch.load(checkpoint_path, map_location=map_location or "cpu")

    if isinstance(checkpoint, dict):
        state_dict = checkpoint.get("model_state_dict") or checkpoint.get("state_dict") or checkpoint
    else:
        state_dict = checkpoint

    if not isinstance(state_dict, dict):
        raise TypeError(f"Unsupported CLIP checkpoint format: {checkpoint_path}")

    cleaned = {}
    for key, value in state_dict.items():
        if key.startswith("module."):
            key = key[len("module.") :]
        if key.startswith("model."):
            key = key[len("model.") :]
        cleaned[key] = value
    model.load_state_dict(cleaned, strict=True)
