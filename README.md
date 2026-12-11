# Multimodal emotion recognition with CLIP

Facial emotion recognition built on **OpenAI CLIP**, benchmarked on the public **FER-2013** test set. The project covers three levels of adaptation, each measured:

1. **Zero-shot** classification with a single prompt
2. Zero-shot with a **prompt ensemble** (5 templates × 2 synonyms per emotion)
3. A **linear probe** (logistic regression) trained on frozen CLIP image embeddings

It also processes **video**, with per-frame predictions and causal temporal smoothing, and **late-fuses** the visual signal with emotion detected in the transcript.

> This is an open reference implementation of the CLIP-based emotion work I led in industry, rebuilt on public data. It contains no proprietary code or customer data.

## Results: FER-2013 test set (7,178 images, 7 classes), CLIP ViT-B/32

| Method | Training images | Accuracy | Macro-F1 |
|---|---|---|---|
| Majority class | – | 24.7% | 0.057 |
| Zero-shot, single prompt | 0 | 40.9% | 0.370 |
| **Zero-shot, prompt ensemble** | 0 | **52.4%** | 0.435 |
| **Linear probe** | 6,436 (≤1,000 per class) | **61.4%** | **0.546** |

![confusion matrix](reports/confusion_matrix.png)

**Takeaways**

- **Prompt engineering is cheap and worth 11.5 accuracy points** with no training data at all.
- **A linear probe adds another 9 points** from about 900 images per class. It trains in seconds on a laptop, with no GPU fine-tuning of the backbone.
- **The errors make sense.** *Disgusted* is confused with *angry* and *fearful* with *sad*/*surprised*. These are the same pairs human annotators disagree on in FER-2013 (human accuracy is reported at roughly 65%). *Disgusted* has only 436 training images, so macro-F1 sits below accuracy.

## Quick start

```bash
pip install -r requirements.txt

# Images: zero-shot top-3 emotions
python -m emotion_clip face1.jpg face2.png

# Video: frame sampling + EMA smoothing + timeline plot, optionally fused with a transcript
python -m emotion_clip --video interview.mp4 --every 0.5 --transcript "I'm really pleased with how it went"

# Benchmark on any folder dataset laid out as <split>/<emotion>/*.png (e.g. FER-2013)
python -m emotion_clip.evaluate --data path/to/fer2013 --train-per-class 1000
```

To reproduce the benchmark, the FER-2013 WebDataset shards are available as `clip-benchmark/wds_fer2013` on the Hugging Face Hub. Extract them into `train/<emotion>/` and `test/<emotion>/` folders.

## Design

| Component | Implementation |
|---|---|
| Image encoder | `openai/clip-vit-base-patch32` via 🤗 Transformers; L2-normalised embeddings, cached to `.npz` |
| Zero-shot head | Cosine similarity to averaged, normalised prompt-ensemble text embeddings, scaled by CLIP's learned temperature |
| Linear probe | scikit-learn logistic regression on frozen embeddings; outputs the full 7-class distribution even when classes are missing from training |
| Video | One frame every *N* seconds through imageio/ffmpeg; exponential moving average across frames (causal, so it also works on a live stream) |
| Text | `j-hartmann/emotion-english-distilroberta-base`, whose 7 labels map one-to-one onto the visual classes |
| Fusion | Weighted late fusion of per-modality class distributions. A missing modality simply drops out. |

## Tests

`pytest -q` runs 5 fast tests: smoothing removes single-frame flicker, fusion weights and normalisation, the linear probe with missing classes, FER folder-name mapping, and video frame sampling on a generated clip. `RUN_CLIP_TESTS=1 pytest -q` adds a test that runs the real CLIP model.

## Next steps

- Larger backbones (ViT-L/14) and face detection plus alignment before encoding
- Fine-tuning the last vision blocks, or a CLIP-Adapter, beyond the linear probe
- Learned fusion weights, and an audio (prosody) modality
- Fairness evaluation across demographic groups before any deployment
