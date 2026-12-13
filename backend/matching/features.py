"""Image features used by the matcher backends. Pure functions on BGR crops."""
from __future__ import annotations

import cv2
import numpy as np

_ORB = cv2.ORB_create(nfeatures=600, scaleFactor=1.2, nlevels=8, edgeThreshold=15, patchSize=21, fastThreshold=12)
_BF = cv2.BFMatcher(cv2.NORM_HAMMING)


def crop(frame: np.ndarray, box, pad: float = 0.0) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Crop a normalised box (optionally padded by a fraction of its size). Returns (crop, pixel box)."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    px1 = int(max(0, (x1 - pad * bw) * w))
    py1 = int(max(0, (y1 - pad * bh) * h))
    px2 = int(min(w, (x2 + pad * bw) * w))
    py2 = int(min(h, (y2 + pad * bh) * h))
    if px2 - px1 < 2 or py2 - py1 < 2:
        return np.zeros((2, 2, 3), np.uint8), (px1, py1, max(px1 + 2, px2), max(py1 + 2, py2))
    return frame[py1:py2, px1:px2], (px1, py1, px2, py2)


def polygon_mask(mask, frame_shape, pixel_box) -> np.ndarray | None:
    """Rasterise Mirage polygons (0..1000 grid, whole image) into a crop-sized uint8 mask."""
    if not mask:
        return None
    polys = mask if isinstance(mask[0], (list, tuple)) else [mask]
    h, w = frame_shape[:2]
    x1, y1, x2, y2 = pixel_box
    m = np.zeros((y2 - y1, x2 - x1), np.uint8)
    drawn = False
    for flat in polys:
        if not isinstance(flat, (list, tuple)) or len(flat) < 6:
            continue
        pts = np.array([[flat[i] / 1000 * w - x1, flat[i + 1] / 1000 * h - y1] for i in range(0, len(flat) - 1, 2)], np.int32)
        cv2.fillPoly(m, [pts], 255)
        drawn = True
    if not drawn or m.sum() < 255 * 20:
        return None
    return m


def color_hist(bgr: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """HSV histogram (H16 x S8 x V8), L1-normalised. Value is kept: many wallets are black or brown."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    if mask is None:
        # centre-weighted: ignore the outer 12% where background leaks into a box
        h, w = bgr.shape[:2]
        mask = np.zeros((h, w), np.uint8)
        mask[int(0.12 * h):max(int(0.12 * h) + 1, int(0.88 * h)), int(0.12 * w):max(int(0.12 * w) + 1, int(0.88 * w))] = 255
    hist = cv2.calcHist([hsv], [0, 1, 2], mask, [16, 8, 8], [0, 180, 0, 256, 0, 256])
    s = hist.sum()
    return (hist / s).astype(np.float32) if s > 0 else hist.astype(np.float32)


def hist_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """1 - Bhattacharyya distance, in [0, 1]."""
    if a is None or b is None or a.sum() == 0 or b.sum() == 0:
        return 0.0
    return float(max(0.0, 1.0 - cv2.compareHist(a, b, cv2.HISTCMP_BHATTACHARYYA)))


def _orb_input(bgr: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = g.shape
    s = 320 / max(h, w) if max(h, w) > 320 else (160 / min(h, w) if min(h, w) < 160 else 1.0)
    if s != 1.0:
        g = cv2.resize(g, (max(8, int(w * s)), max(8, int(h * s))), interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
    return cv2.equalizeHist(g)


def orb_features(bgr: np.ndarray):
    kp, desc = _ORB.detectAndCompute(_orb_input(bgr), None)
    return kp, desc


def orb_inliers(f1, f2, ratio: float = 0.75) -> int:
    kp1, d1 = f1
    kp2, d2 = f2
    if d1 is None or d2 is None or len(kp1) < 8 or len(kp2) < 8:
        return 0
    good = []
    for pair in _BF.knnMatch(d1, d2, k=2):
        if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance:
            good.append(pair[0])
    if len(good) < 8:
        return 0
    src = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    _, inl = cv2.findHomography(src, dst, cv2.RANSAC, 6.0)
    return int(inl.sum()) if inl is not None else 0


def gray(bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr


def patch_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Normalised cross-correlation of two grey patches of the same region, in [0, 1].

    Gain- and offset-invariant (robust to global lighting). Two flat, textureless
    patches have no correlation to measure; they are compared by mean brightness.
    """
    if a.shape != b.shape:
        b = cv2.resize(b, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA)
    a, b = a.astype(np.float32), b.astype(np.float32)
    sa, sb = float(a.std()), float(b.std())
    if sa < 4.0 and sb < 4.0:
        return float(max(0.0, 1.0 - abs(float(a.mean()) - float(b.mean())) / 40.0))
    if sa < 4.0 or sb < 4.0:
        return 0.0
    r = float(cv2.matchTemplate(a, b, cv2.TM_CCOEFF_NORMED)[0, 0])
    return max(0.0, r)


def search_template(frame_gray: np.ndarray, template: np.ndarray, box, pad: float = 0.35):
    """Find a remembered patch near its old location. Returns (best NCC, normalised box) or (0, None)."""
    h, w = frame_gray.shape[:2]
    th, tw = template.shape[:2]
    if th < 8 or tw < 8:
        return 0.0, None
    region, (x1, y1, x2, y2) = crop(frame_gray, box, pad)
    if region.shape[0] < th or region.shape[1] < tw:
        return 0.0, None
    if float(template.std()) < 4.0:
        return 0.0, None
    res = cv2.matchTemplate(region.astype(np.float32), template.astype(np.float32), cv2.TM_CCOEFF_NORMED)
    _, mx, _, loc = cv2.minMaxLoc(res)
    bx1, by1 = x1 + loc[0], y1 + loc[1]
    return float(max(0.0, mx)), [bx1 / w, by1 / h, (bx1 + tw) / w, (by1 + th) / h]


# ---------------------------------------------------------------------------- whole-frame relocalization
# When Mirage gives no usable box and the object is not at its last location, ECHO searches the whole
# frame for the enrolled appearance with ORB keypoints + a RANSAC homography. This is classic feature
# matching against the user's own reference crops (no learning, no identity of people involved).
# Both detectors MUST share patchSize: ORB descriptors from different patch sizes are not comparable.
_ORB_FRAME = cv2.ORB_create(nfeatures=3000, scaleFactor=1.2, nlevels=8, edgeThreshold=21, patchSize=21, fastThreshold=10)
_ORB_REF = cv2.ORB_create(nfeatures=600, scaleFactor=1.2, nlevels=8, edgeThreshold=21, patchSize=21, fastThreshold=8)
RELOC_MAX_SIDE = 960
REF_PAD = 22          # replicate-pad reference crops so keypoints near their edges survive


_ORB_TILE = cv2.ORB_create(nfeatures=500, scaleFactor=1.2, nlevels=8, edgeThreshold=21, patchSize=21, fastThreshold=7)


def frame_keypoints(frame_gray: np.ndarray, nx: int = 4, ny: int = 3):
    """ORB on the (downscaled) full frame, detected per tile so keypoints cover the whole desk instead of
    piling up on the most textured object (e.g. a keyboard). Returns (keypoints, descriptors, scale)."""
    h, w = frame_gray.shape[:2]
    s = min(1.0, RELOC_MAX_SIDE / max(h, w))
    g = cv2.resize(frame_gray, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else frame_gray
    H, W = g.shape[:2]
    kps = []
    mask = np.zeros_like(g)
    for iy in range(ny):
        for ix in range(nx):
            mask[:] = 0
            mask[iy * H // ny:(iy + 1) * H // ny, ix * W // nx:(ix + 1) * W // nx] = 255
            kps += _ORB_TILE.detect(g, mask)
    kp, desc = _ORB_FRAME.compute(g, kps)
    return kp, desc, s


def ref_keypoints(ref_bgr: np.ndarray, scale: float):
    g = gray(ref_bgr)
    if scale != 1.0:
        g = cv2.resize(g, (max(8, int(g.shape[1] * scale)), max(8, int(g.shape[0] * scale))), interpolation=cv2.INTER_AREA)
    h, w = g.shape[:2]
    g = cv2.copyMakeBorder(g, REF_PAD, REF_PAD, REF_PAD, REF_PAD, cv2.BORDER_REPLICATE)
    kp, desc = _ORB_REF.detectAndCompute(g, None)
    return kp, desc, (h, w)


def relocate(frame_feats, ref_feats, frame_shape, min_inliers: int = 12, ratio: float = 0.75):
    """Find a reference crop anywhere in the frame. Returns (inliers, normalised box) or (0, None)."""
    fkp, fdesc, s = frame_feats
    rkp, rdesc, (rh, rw) = ref_feats
    if fdesc is None or rdesc is None or len(rkp) < 8 or len(fkp) < 8:
        return 0, None
    good = []
    for pair in _BF.knnMatch(rdesc, fdesc, k=2):
        if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance:
            good.append(pair[0])
    if len(good) < min_inliers:
        return 0, None
    src = np.float32([rkp[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([fkp[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    if H is None or inl is None:
        return 0, None
    n = int(inl.sum())
    if n < min_inliers or n < 0.25 * len(good):
        return 0, None
    P = REF_PAD
    corners = cv2.perspectiveTransform(np.float32([[P, P], [P + rw, P], [P + rw, P + rh], [P, P + rh]]).reshape(-1, 1, 2), H).reshape(-1, 2)
    if not cv2.isContourConvex(corners.astype(np.float32)):
        return 0, None
    area = cv2.contourArea(corners.astype(np.float32))
    if not (0.3 * rw * rh <= area <= 3.0 * rw * rh):       # the object should appear at a similar scale on the same desk
        return 0, None
    h, w = frame_shape[:2]
    xs, ys = corners[:, 0] / s, corners[:, 1] / s
    box = [float(max(0, xs.min()) / w), float(max(0, ys.min()) / h), float(min(w, xs.max()) / w), float(min(h, ys.max()) / h)]
    if box[2] - box[0] < 0.01 or box[3] - box[1] < 0.01:
        return 0, None
    return n, box
