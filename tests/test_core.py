import os

import numpy as np
import pytest
from PIL import Image

from emotion_clip.core import EMOTIONS, LinearProbe, late_fusion, load_image_folder, read_video_frames, smooth_timeline


def test_smoothing_suppresses_single_frame_flicker():
    probs = np.tile(np.eye(len(EMOTIONS))[EMOTIONS.index("happy")], (20, 1))
    probs[10] = np.eye(len(EMOTIONS))[EMOTIONS.index("angry")]   # one noisy frame
    smoothed = smooth_timeline(probs, alpha=0.3)
    assert smoothed.argmax(1).tolist() == [EMOTIONS.index("happy")] * 20
    np.testing.assert_allclose(smoothed.sum(1), 1.0)


def test_late_fusion_weights_and_normalisation():
    visual = np.array([0, 0, 0, 1.0, 0, 0, 0])   # happy
    text = np.array([0, 0, 0, 0, 0, 1.0, 0])     # sad
    fused = late_fusion({"visual": visual, "text": text}, {"visual": 0.7, "text": 0.3})
    assert fused.argmax() == EMOTIONS.index("happy")
    assert fused[EMOTIONS.index("sad")] == pytest.approx(0.3)
    assert late_fusion({"visual": visual}, {"visual": 1.0, "text": 1.0}).argmax() == EMOTIONS.index("happy")


def test_linear_probe_handles_missing_classes():
    rng = np.random.default_rng(0)
    centers = rng.normal(size=(3, 16))
    y = np.repeat([0, 3, 5], 30)                       # only 3 of 7 emotions present
    x = centers[np.searchsorted([0, 3, 5], y)] + 0.05 * rng.normal(size=(90, 16))
    p = LinearProbe().fit(x, y).predict_proba(x)
    assert p.shape == (90, len(EMOTIONS))
    assert (p.argmax(1) == y).mean() == 1.0
    assert p[:, [1, 2, 4, 6]].sum() == 0


def test_load_image_folder_maps_fer_names(tmp_path):
    for name in ["happy", "fear", "surprise", "not_an_emotion"]:
        (tmp_path / name).mkdir()
        for i in range(2):
            Image.new("L", (8, 8)).save(tmp_path / name / f"{i}.png")
    paths, labels = load_image_folder(tmp_path)
    assert sorted(set(labels.tolist())) == sorted(EMOTIONS.index(e) for e in ["happy", "fearful", "surprised"])
    assert len(paths) == 6


def test_read_video_frames_sampling(tmp_path):
    imageio = pytest.importorskip("imageio")
    path = tmp_path / "clip.mp4"
    with imageio.get_writer(str(path), fps=10, codec="libx264", macro_block_size=1) as w:
        for i in range(30):                    # 3 seconds
            w.append_data(np.full((32, 32, 3), i * 8, np.uint8))
    frames, times = read_video_frames(path, every_seconds=0.5)
    assert len(frames) == 6
    assert times == pytest.approx([0, 0.5, 1.0, 1.5, 2.0, 2.5])


@pytest.mark.skipif(not os.environ.get("RUN_CLIP_TESTS"), reason="downloads CLIP weights; set RUN_CLIP_TESTS=1")
def test_zero_shot_probabilities_are_valid():
    from emotion_clip.core import ClipEmotionModel

    model = ClipEmotionModel()
    p = model.zero_shot(model.embed_images([Image.new("RGB", (224, 224), "gray")]))
    assert p.shape == (1, len(EMOTIONS)) and np.isclose(p.sum(), 1.0)
