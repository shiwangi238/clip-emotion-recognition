"""CLIP-based emotion recognition: zero-shot, linear probe, video timelines, fusion."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from PIL import Image

EMOTIONS = ["angry", "disgusted", "fearful", "happy", "neutral", "sad", "surprised"]

# Prompt ensembling: averaging several phrasings per class gives a more robust
# text embedding than a single template (Radford et al., 2021).
TEMPLATES = [
    "a photo of a {} face.",
    "a close-up photo of a person looking {}.",
    "a {} facial expression.",
    "a cropped face of a {} person.",
    "a video frame of someone who looks {}.",
]
SYNONYMS = {
    "angry": ["angry", "furious"],
    "disgusted": ["disgusted", "repulsed"],
    "fearful": ["fearful", "scared"],
    "happy": ["happy", "smiling"],
    "neutral": ["neutral", "expressionless"],
    "sad": ["sad", "unhappy"],
    "surprised": ["surprised", "astonished"],
}


@dataclass
class ClipEmotionModel:
    model_name: str = "openai/clip-vit-base-patch32"
    device: str | None = None
    _model: object = field(default=None, repr=False)
    _processor: object = field(default=None, repr=False)
    _text_emb: torch.Tensor | None = field(default=None, repr=False)

    def __post_init__(self):
        from transformers import CLIPModel, CLIPProcessor

        if self.device is None:
            self.device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        if self._model is None:
            self._model = CLIPModel.from_pretrained(self.model_name).to(self.device).eval()
            self._processor = CLIPProcessor.from_pretrained(self.model_name)

    @torch.no_grad()
    def embed_images(self, images: list[Image.Image], batch_size: int = 32) -> np.ndarray:
        out = []
        for i in range(0, len(images), batch_size):
            inputs = self._processor(images=[im.convert("RGB") for im in images[i:i + batch_size]], return_tensors="pt")
            feats = self._model.get_image_features(pixel_values=inputs["pixel_values"].to(self.device))
            out.append(torch.nn.functional.normalize(_as_tensor(feats), dim=-1).cpu())
        return torch.cat(out).numpy()

    @torch.no_grad()
    def class_text_embeddings(self) -> torch.Tensor:
        if self._text_emb is None:
            rows = []
            for emo in EMOTIONS:
                prompts = [t.format(s) for s in SYNONYMS[emo] for t in TEMPLATES]
                inputs = self._processor(text=prompts, return_tensors="pt", padding=True)
                feats = self._model.get_text_features(**{k: v.to(self.device) for k, v in inputs.items()})
                feats = torch.nn.functional.normalize(_as_tensor(feats), dim=-1).mean(0)
                rows.append(torch.nn.functional.normalize(feats, dim=0))
            self._text_emb = torch.stack(rows).cpu()
        return self._text_emb

    def zero_shot(self, image_embeddings: np.ndarray) -> np.ndarray:
        """Class probabilities, shape (n_images, n_emotions)."""
        scale = float(self._model.logit_scale.exp().item())
        logits = scale * torch.from_numpy(image_embeddings) @ self.class_text_embeddings().T
        return logits.softmax(-1).numpy()


def _as_tensor(feats) -> torch.Tensor:
    # Newer transformers versions may return a model-output object instead of a tensor.
    return feats if isinstance(feats, torch.Tensor) else feats.pooler_output


class LinearProbe:
    """Logistic regression on frozen CLIP embeddings: the standard, cheap way to adapt
    CLIP to a labelled dataset without fine-tuning the backbone."""

    def __init__(self):
        from sklearn.linear_model import LogisticRegression

        self.clf = LogisticRegression(max_iter=3000)

    def fit(self, emb: np.ndarray, labels: np.ndarray) -> "LinearProbe":
        self.clf.fit(emb, labels)
        return self

    def predict_proba(self, emb: np.ndarray) -> np.ndarray:
        """Probabilities over all EMOTIONS, even if some classes were absent in training."""
        p = np.zeros((len(emb), len(EMOTIONS)))
        p[:, self.clf.classes_] = self.clf.predict_proba(emb)
        return p


def smooth_timeline(probs: np.ndarray, alpha: float = 0.3) -> np.ndarray:
    """Exponential moving average over frames: suppresses single-frame flicker in
    per-frame predictions while staying causal (usable on a live stream)."""
    out = np.empty_like(probs)
    acc = probs[0]
    for t, p in enumerate(probs):
        acc = alpha * p + (1 - alpha) * acc
        out[t] = acc
    return out


def late_fusion(modal_probs: dict[str, np.ndarray], weights: dict[str, float] | None = None) -> np.ndarray:
    """Weighted average of per-modality class probabilities (e.g. face frames and
    transcript text). Missing modalities are simply left out of the dict."""
    weights = weights or {k: 1.0 for k in modal_probs}
    total = sum(weights[k] for k in modal_probs)
    fused = sum(weights[k] * np.asarray(p) for k, p in modal_probs.items()) / total
    return fused / fused.sum(-1, keepdims=True)


def read_video_frames(path: str | Path, every_seconds: float = 0.5, max_frames: int = 240) -> tuple[list[Image.Image], list[float]]:
    """Sample one frame every ``every_seconds`` (uses the ffmpeg backend of imageio)."""
    import imageio

    reader = imageio.get_reader(str(path), "ffmpeg")
    fps = float(reader.get_meta_data().get("fps", 25.0))
    step = max(1, round(fps * every_seconds))
    frames, times = [], []
    try:
        for i, frame in enumerate(reader):
            if i % step == 0:
                frames.append(Image.fromarray(frame))
                times.append(i / fps)
                if len(frames) >= max_frames:
                    break
    finally:
        reader.close()
    return frames, times


def load_image_folder(root: str | Path, limit_per_class: int | None = None) -> tuple[list[Path], np.ndarray]:
    """``root/<emotion>/*.jpg|png``. Folder names are matched to EMOTIONS (FER-2013 style:
    'disgust' -> disgusted, 'fear' -> fearful, 'surprise' -> surprised)."""
    alias = {"disgust": "disgusted", "fear": "fearful", "surprise": "surprised"}
    paths, labels = [], []
    for d in sorted(Path(root).iterdir()):
        if not d.is_dir():
            continue
        name = alias.get(d.name.lower(), d.name.lower())
        if name not in EMOTIONS:
            continue
        files = sorted(p for p in d.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})[:limit_per_class]
        paths += files
        labels += [EMOTIONS.index(name)] * len(files)
    return paths, np.array(labels)
