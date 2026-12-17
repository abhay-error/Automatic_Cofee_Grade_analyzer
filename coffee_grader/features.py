"""Bean segmentation and hand-crafted feature extraction (CIELAB, LBP, GLCM, Gabor, shape).

The pipeline mirrors the classical stage of the coffee-grading papers: isolate the bean
(ROI), then describe it with colour, texture and morphology features.
"""
from __future__ import annotations

import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

MAX_SIDE = 1024          # work on a downscaled copy: faster, and scale-stable features
LBP_P, LBP_R = 8, 1      # uniform LBP -> P + 2 = 10 bins
GLCM_PROPS = ("contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM")
GABOR_ANGLES = (0, 45, 90, 135)


def load_image(path_or_array) -> np.ndarray:
    """Load a BGR image and downscale so the longest side is MAX_SIDE."""
    img = cv2.imread(str(path_or_array)) if not isinstance(path_or_array, np.ndarray) else path_or_array
    if img is None:
        raise ValueError(f"Could not read image: {path_or_array}")
    h, w = img.shape[:2]
    scale = MAX_SIDE / max(h, w)
    if scale < 1:
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return img


def _bean_contours(img: np.ndarray):
    """Return (list of bean-like contours, mask shape).

    The background (paper) colour is estimated from the image border; every pixel is scored
    by its CIELAB distance from it. Shadows are mostly neutral grey, so chroma is weighted
    above lightness to keep the bean and drop its shadow.
    """
    blur = cv2.GaussianBlur(img, (0, 0), 2)
    lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB).astype(np.float32)
    h, w = lab.shape[:2]
    # Local background: median over a coarse copy. The bean is small, so the median ignores it
    # while following uneven lighting and tinted paper.
    small = cv2.resize(lab, (w // 8, h // 8), interpolation=cv2.INTER_AREA)
    bg = np.stack([cv2.medianBlur(small[..., i].astype(np.uint8), 31) for i in range(3)], -1).astype(np.float32)
    bg = cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR)
    d = lab - bg
    # Chroma outweighs lightness so a neutral grey shadow scores lower than the bean.
    score = np.sqrt((2.0 * d[..., 1]) ** 2 + (2.0 * d[..., 2]) ** 2 + (0.6 * np.minimum(d[..., 0], 0)) ** 2)
    score8 = np.clip(score, 0, 255).astype(np.uint8)
    otsu, _ = cv2.threshold(score8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, mask = cv2.threshold(score8, max(otsu, 12), 255, cv2.THRESH_BINARY)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    frame = h * w
    good = []
    for c in cnts:
        x, y, cw, ch = cv2.boundingRect(c)
        area = cv2.contourArea(c)
        touches = x <= 2 or y <= 2 or x + cw >= w - 2 or y + ch >= h - 2
        if 0.0005 * frame < area < 0.25 * frame and not touches:
            good.append(c)
    return good, mask.shape


def _fill(contours, shape):
    m = np.zeros(shape, np.uint8)
    cv2.drawContours(m, contours, -1, 255, -1)
    return m


def segment_bean(img: np.ndarray):
    """Return (mask, contour) of the largest bean-like blob, or (None, None)."""
    good, shape = _bean_contours(img)
    if not good:
        return None, None
    c = max(good, key=cv2.contourArea)
    return _fill([c], shape), c


def segment_all(img: np.ndarray, min_rel_area: float = 0.25, max_beans: int = 60):
    """Every bean in the photo as a list of contours, largest first.

    Blobs smaller than `min_rel_area` of the biggest one are treated as dust and dropped.
    Beans should be spaced apart: touching beans merge into one blob.
    """
    good, _ = _bean_contours(img)
    if not good:
        return []
    top = max(cv2.contourArea(c) for c in good)
    keep = [c for c in good if cv2.contourArea(c) >= min_rel_area * top]
    return sorted(keep, key=cv2.contourArea, reverse=True)[:max_beans]


def white_balance(img, mask, target: float = 235.0):
    """Scale each channel so the paper (everything away from the bean) becomes a fixed light grey.

    Without this, the model can learn lighting and paper tint instead of bean quality, which
    inflates accuracy on datasets where each grade was photographed in a different setting.
    """
    far = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))) == 0
    bg = np.median(img[far].reshape(-1, 3), axis=0).astype(np.float32)
    return np.clip(img.astype(np.float32) * (target / np.maximum(bg, 1.0)), 0, 255).astype(np.uint8)


def bean_crop(img_wb: np.ndarray, contour, size: int = 224):
    """Bean on a neutral grey square (size x size, BGR). Shared by training and inference so
    the two always see identical input. `img_wb` must already be white-balanced."""
    mask = _fill([contour], img_wb.shape[:2])
    x, y, w, h = cv2.boundingRect(contour)
    pad = int(0.08 * max(w, h)) + 2
    x0, y0 = max(x - pad, 0), max(y - pad, 0)
    x1, y1 = min(x + w + pad, img_wb.shape[1]), min(y + h + pad, img_wb.shape[0])
    roi, m = img_wb[y0:y1, x0:x1].copy(), mask[y0:y1, x0:x1]
    roi[m == 0] = 128
    side = max(roi.shape[:2])
    canvas = np.full((side, side, 3), 128, np.uint8)
    oy, ox = (side - roi.shape[0]) // 2, (side - roi.shape[1]) // 2
    canvas[oy:oy + roi.shape[0], ox:ox + roi.shape[1]] = roi
    return cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)


def extract_beans(img: np.ndarray, size: int = 224):
    """Segment every bean and return [(contour, 224x224 crop)], white-balanced against the paper."""
    contours = segment_all(img)
    if not contours:
        return []
    wb = white_balance(img, _fill(contours, img.shape[:2]))
    return [(c, bean_crop(wb, c, size)) for c in contours]


def crop_to_bean(img, mask, pad: int = 8):
    x, y, w, h = cv2.boundingRect(mask)
    x0, y0 = max(x - pad, 0), max(y - pad, 0)
    x1, y1 = min(x + w + pad, img.shape[1]), min(y + h + pad, img.shape[0])
    return img[y0:y1, x0:x1], mask[y0:y1, x0:x1]


def _color_features(crop, m):
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[..., 0] *= 100 / 255.0       # OpenCV 8-bit Lab -> L*a*b* ranges
    lab[..., 1:] -= 128.0
    px = lab[m > 0]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)[m > 0].astype(np.float32)
    f = list(px.mean(0)) + list(px.std(0))              # L*,a*,b* mean/std  (6)
    f += [hsv[:, 0].mean(), hsv[:, 1].mean(), hsv[:, 2].mean()]   # H,S,V mean (3)
    f += [float(np.percentile(px[:, 0], 10)), float(np.percentile(px[:, 0], 90))]  # L* spread (2)
    return f


def _texture_features(crop, m):
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    f: list[float] = []
    lbp = local_binary_pattern(gray, LBP_P, LBP_R, method="uniform")
    hist, _ = np.histogram(lbp[m > 0], bins=LBP_P + 2, range=(0, LBP_P + 2), density=True)
    f += list(hist)                                      # LBP histogram (10)
    q = (gray // 8).astype(np.uint8)                     # 32 grey levels
    q[m == 0] = 0
    glcm = graycomatrix(q, [1, 2], [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4], levels=32, symmetric=True, normed=True)
    f += [float(graycoprops(glcm, p).mean()) for p in GLCM_PROPS]   # GLCM (6)
    for ang in GABOR_ANGLES:                             # Gabor mean/std per angle (8)
        kern = cv2.getGaborKernel((21, 21), 4.0, np.deg2rad(ang), 10.0, 0.5, 0, ktype=cv2.CV_32F)
        r = cv2.filter2D(gray.astype(np.float32), cv2.CV_32F, kern)[m > 0]
        f += [float(np.abs(r).mean()), float(r.std())]
    return f


def _shape_features(contour, mask, scale_ref):
    area = cv2.contourArea(contour)
    per = cv2.arcLength(contour, True)
    hull = cv2.convexHull(contour)
    solidity = area / max(cv2.contourArea(hull), 1e-6)
    (cx, cy), (MA, ma), _ = cv2.fitEllipse(contour) if len(contour) >= 5 else ((0, 0), (1, 1), 0)
    major, minor = max(MA, ma), max(min(MA, ma), 1e-6)
    circ = 4 * np.pi * area / max(per**2, 1e-6)
    rect = cv2.minAreaRect(contour)
    rw, rh = max(rect[1]), max(min(rect[1]), 1e-6)
    hu = cv2.HuMoments(cv2.moments(mask)).ravel()
    hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-12)
    return [area / scale_ref, per / np.sqrt(scale_ref), major / minor, solidity, circ,
            rw / rh, area / max(rw * rh, 1e-6), float(hu[0]), float(hu[1])]   # (9)


def feature_names() -> list[str]:
    n = ["L_mean", "a_mean", "b_mean", "L_std", "a_std", "b_std", "H_mean", "S_mean", "V_mean", "L_p10", "L_p90"]
    n += [f"lbp_{i}" for i in range(LBP_P + 2)] + [f"glcm_{p}" for p in GLCM_PROPS]
    n += [f"gabor_{a}_{s}" for a in GABOR_ANGLES for s in ("mean", "std")]
    n += ["area", "perimeter", "aspect_ratio", "solidity", "circularity", "rect_ratio", "extent", "hu1", "hu2"]
    return n


def extract_features(img: np.ndarray):
    """Return (feature_vector, mask, contour) or raise ValueError if no bean is found."""
    mask, contour = segment_bean(img)
    if mask is None:
        raise ValueError("No bean detected: use a single bean on a plain, light background.")
    img = white_balance(img, mask)
    crop, m = crop_to_bean(img, mask)
    shape_ref = float(img.shape[0] * img.shape[1])   # normalise area by frame size
    vec = _color_features(crop, m) + _texture_features(crop, m) + _shape_features(contour, mask, shape_ref)
    return np.asarray(vec, dtype=np.float32), mask, contour
