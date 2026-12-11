"""Benchmark on an image-folder dataset such as FER-2013:

    python -m emotion_clip.evaluate --data path/to/fer2013 [--train-per-class 1000]

Compares (1) zero-shot with a single prompt, (2) zero-shot with a prompt
ensemble and (3) a linear probe on frozen CLIP image embeddings.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from .core import EMOTIONS, ClipEmotionModel, LinearProbe, _as_tensor, load_image_folder


def embed_folder(model: ClipEmotionModel, root: Path, limit: int | None, cache: Path) -> tuple[np.ndarray, np.ndarray]:
    if cache.exists():
        d = np.load(cache)
        return d["emb"], d["y"]
    paths, y = load_image_folder(root, limit)
    emb = np.concatenate([model.embed_images([Image.open(p) for p in paths[i:i + 256]])
                          for i in range(0, len(paths), 256)])
    np.savez_compressed(cache, emb=emb, y=y)
    return emb, y


@torch.no_grad()
def single_prompt_zero_shot(model: ClipEmotionModel, emb: np.ndarray) -> np.ndarray:
    inputs = model._processor(text=[f"a photo of a {e} face." for e in EMOTIONS], return_tensors="pt", padding=True)
    feats = model._model.get_text_features(**{k: v.to(model.device) for k, v in inputs.items()})
    text = torch.nn.functional.normalize(_as_tensor(feats), dim=-1).cpu()
    return (torch.from_numpy(emb) @ text.T).softmax(-1).numpy()


def summarise(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    pred = p.argmax(1)
    return {"accuracy": round(float(accuracy_score(y, pred)), 4),
            "macro_f1": round(float(f1_score(y, pred, average="macro")), 4)}


def plot_confusion(y: np.ndarray, p: np.ndarray, title: str, path: Path) -> None:
    cm = confusion_matrix(y, p.argmax(1), normalize="true", labels=range(len(EMOTIONS)))
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(EMOTIONS)), EMOTIONS, rotation=45, ha="right")
    ax.set_yticks(range(len(EMOTIONS)), EMOTIONS)
    for i in range(len(EMOTIONS)):
        for j in range(len(EMOTIONS)):
            ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if cm[i, j] > 0.5 else "black")
    ax.set(xlabel="Predicted", ylabel="True", title=title)
    fig.colorbar(im, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder with train/<emotion>/ and test/<emotion>/")
    ap.add_argument("--model", default="openai/clip-vit-base-patch32")
    ap.add_argument("--train-per-class", type=int, default=1000)
    ap.add_argument("--out", default="reports")
    args = ap.parse_args()
    out, data = Path(args.out), Path(args.data)
    out.mkdir(exist_ok=True)
    tag = args.model.split("/")[-1]

    model = ClipEmotionModel(args.model)
    test_emb, y_test = embed_folder(model, data / "test", None, data / f"emb_test_{tag}.npz")
    train_emb, y_train = embed_folder(model, data / "train", args.train_per_class,
                                      data / f"emb_train{args.train_per_class}_{tag}.npz")
    print(f"test images: {len(y_test)}  probe training images: {len(y_train)}")

    majority = np.eye(len(EMOTIONS))[np.full(len(y_test), np.bincount(y_test).argmax())]
    probe = LinearProbe().fit(train_emb, y_train)
    p_probe = probe.predict_proba(test_emb)
    results = {
        "majority_class": summarise(y_test, majority),
        "zero_shot_single_prompt": summarise(y_test, single_prompt_zero_shot(model, test_emb)),
        "zero_shot_prompt_ensemble": summarise(y_test, model.zero_shot(test_emb)),
        "linear_probe": summarise(y_test, p_probe),
    }
    for k, v in results.items():
        print(f"{k:28s} acc={v['accuracy']:.3f}  macro-F1={v['macro_f1']:.3f}")

    plot_confusion(y_test, p_probe, f"Linear probe ({tag}), FER-2013 test", out / "confusion_matrix.png")
    (out / "metrics.json").write_text(json.dumps(
        {"model": args.model, "n_test": int(len(y_test)), "n_probe_train": int(len(y_train)), **results}, indent=2))
    print(f"wrote {out}/confusion_matrix.png and {out}/metrics.json")


if __name__ == "__main__":
    main()
