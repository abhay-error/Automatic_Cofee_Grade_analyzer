import cv2
import numpy as np
import pytest

from coffee_grader.features import extract_beans, extract_features, feature_names, segment_all


def paper(w=640, h=400, seed=0):
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), 232, np.uint8)
    return np.clip(img + rng.normal(0, 2, img.shape), 0, 255).astype(np.uint8)


def add_bean(img, cx, cy, color=(40, 90, 120)):
    cv2.ellipse(img, (cx, cy), (38, 26), 30, 0, 360, color, -1)
    cv2.line(img, (cx - 20, cy + 8), (cx + 20, cy - 8), (20, 40, 60), 2)
    return img


def test_single_bean_found():
    img = add_bean(paper(), 320, 200)
    assert len(segment_all(img)) == 1


def test_multiple_beans_found_and_cropped():
    img = paper()
    for x, y in [(120, 120), (320, 200), (520, 280)]:
        add_bean(img, x, y)
    beans = extract_beans(img)
    assert len(beans) == 3
    assert all(c.shape == (224, 224, 3) for _, c in beans)


def test_empty_paper_has_no_beans():
    assert extract_beans(paper()) == []


def test_feature_vector_length_matches_names():
    vec, mask, contour = extract_features(add_bean(paper(), 300, 200))
    assert len(vec) == len(feature_names()) == 44
    assert np.isfinite(vec).all()


def test_extract_features_raises_without_bean():
    with pytest.raises(ValueError):
        extract_features(paper())
