"""Predict emotions for images or a video.

    python -m emotion_clip face1.jpg face2.png
    python -m emotion_clip --video interview.mp4 [--every 0.5] [--transcript "I am really pleased"]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from .core import EMOTIONS, ClipEmotionModel, late_fusion, read_video_frames, smooth_timeline


TEXT_MODEL = "j-hartmann/emotion-english-distilroberta-base"
TEXT_LABELS = {"anger": "angry", "disgust": "disgusted", "fear": "fearful", "joy": "happy",
               "neutral": "neutral", "sadness": "sad", "surprise": "surprised"}


def text_emotion_probs(text: str, model_name: str = TEXT_MODEL) -> np.ndarray:
    """Transcript emotion from a dedicated text classifier whose 7 labels map
    one-to-one onto EMOTIONS, so it plugs straight into ``late_fusion``."""
    from transformers import pipeline

    scores = pipeline("text-classification", model=model_name, top_k=None)(text)
    scores = scores[0] if isinstance(scores[0], list) else scores
    p = np.zeros(len(EMOTIONS))
    for s in scores:
        p[EMOTIONS.index(TEXT_LABELS[s["label"]])] = s["score"]
    return p / p.sum()


def plot_timeline(times: list[float], probs: np.ndarray, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.stackplot(times, probs.T, labels=EMOTIONS, alpha=0.85)
    ax.set(xlim=(times[0], times[-1]), ylim=(0, 1), xlabel="time (s)", ylabel="probability",
           title="Emotion timeline (EMA-smoothed)")
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1), fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="*")
    ap.add_argument("--video")
    ap.add_argument("--every", type=float, default=0.5, help="seconds between sampled frames")
    ap.add_argument("--transcript", help="optional transcript text to fuse with the visual signal")
    ap.add_argument("--model", default="openai/clip-vit-base-patch32")
    ap.add_argument("--out", default="reports/timeline.png")
    args = ap.parse_args()
    if not args.images and not args.video:
        ap.error("give image paths or --video")

    model = ClipEmotionModel(args.model)
    if args.images:
        probs = model.zero_shot(model.embed_images([Image.open(p) for p in args.images]))
        for path, p in zip(args.images, probs):
            top = np.argsort(p)[::-1][:3]
            print(f"{path}: " + ", ".join(f"{EMOTIONS[i]} {p[i]:.2f}" for i in top))
        return

    frames, times = read_video_frames(args.video, args.every)
    probs = smooth_timeline(model.zero_shot(model.embed_images(frames)))
    plot_timeline(times, probs, Path(args.out))
    visual = probs.mean(0)
    modalities = {"visual": visual}
    if args.transcript:
        modalities["text"] = text_emotion_probs(args.transcript)
    fused = late_fusion(modalities, {"visual": 0.6, "text": 0.4})
    for name, p in {**modalities, "fused": fused}.items():
        print(f"{name:7s} " + ", ".join(f"{EMOTIONS[i]} {p[i]:.2f}" for i in np.argsort(p)[::-1][:3]))
    print(f"{len(frames)} frames analysed; timeline written to {args.out}")


if __name__ == "__main__":
    main()
