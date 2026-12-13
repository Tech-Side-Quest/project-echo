"""Personal-object matcher: "is this MY wallet, and where is it?"

Generic recognition ("this looks like a wallet") is Mirage's label. Personal
recognition ("this appears to be the wallet you enrolled") is decided here from
several independent cues, each an interchangeable backend:

    histogram   HSV colour distribution vs the enrolled reference crops
    orb         ORB keypoints + RANSAC homography inliers vs the references
    size        box area vs the area the object had on this desk
    label       Mirage's label agrees with the object's name / enrolled label
    continuity  the candidate is where the object was last confirmed
    anchor      NCC of the patch at the last confirmed location vs how it looked
                then (finds the object even when Mirage misses it)
    background  NCC of that patch vs the calibrated empty desk (proves absence)

Decision for one observation (``evaluate``):
  1. score every Mirage detection in the desk region (+ the anchor box itself);
  2. best fused score >= found_threshold            -> found
  3. else anchor patch still looks like the object  -> found (Mirage missed it)
  4. else something big / a person covers the anchor -> occluded
  5. else the anchor shows the empty desk again      -> absent (strong evidence)
  6. else nothing matches and no background is known -> absent (weaker evidence)
  7. otherwise                                       -> uncertain
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..config import MatchSettings
from ..tracking.tracker import iou
from . import features as F

LABEL_SYNONYMS = {
    "wallet": {"wallet", "purse", "billfold", "card holder", "cardholder", "leather wallet", "card case", "money clip", "pouch", "clutch"},
    "keys": {"key", "keys", "keychain", "key chain", "keyring", "key ring", "car key", "fob"},
    "headphones": {"headphones", "headphone", "headset", "earphones", "earbuds", "earbud", "airpods", "ear buds", "headband"},
    "phone": {"phone", "smartphone", "cell phone", "mobile phone", "iphone", "mobile"},
    "notebook": {"notebook", "book", "journal", "notepad", "diary"},
    "glasses": {"glasses", "sunglasses", "spectacles", "eyeglasses"},
    "watch": {"watch", "wristwatch", "smartwatch"},
    "mug": {"mug", "cup", "coffee cup", "coffee mug", "tea cup"},
}


def label_family(name: str) -> set[str]:
    n = name.lower().strip()
    for key, fam in LABEL_SYNONYMS.items():
        if n == key or n in fam or (n.endswith("s") and n[:-1] in fam):
            return fam | {key}
    return {n, n.rstrip("s")}


@dataclass
class Reference:
    kind: str                       # enrollment | desk | manual
    image: np.ndarray               # BGR crop
    mask: np.ndarray | None
    area: float | None              # normalised box area when captured on the desk (None for hand-held)
    hist: np.ndarray = field(init=False)
    orb: tuple = field(init=False)
    reloc: tuple | None = field(init=False, default=None)    # (frame scale, whole-frame relocalization features)

    def __post_init__(self) -> None:
        self.hist = F.color_hist(self.image, self.mask)
        self.orb = F.orb_features(self.image)


@dataclass
class ObjectModel:
    object_id: str
    name: str
    category: str | None
    labels: set[str]                                  # acceptable Mirage labels (name family + enrolled labels)
    references: list[Reference] = field(default_factory=list)
    anchor_patch: np.ndarray | None = None            # grey patch at the last confirmed location
    anchor_patch_box: list | None = None
    max_refs: int = 8

    def add_reference(self, ref: Reference) -> None:
        self.references.append(ref)
        # keep enrollment/manual references; roll desk references
        if len(self.references) > self.max_refs:
            for i, r in enumerate(self.references):
                if r.kind == "desk":
                    del self.references[i]
                    break

    def desk_area(self) -> float | None:
        areas = [r.area for r in self.references if r.area]
        return float(np.median(areas)) if areas else None


@dataclass
class Candidate:
    box: list
    label: str | None
    model_score: float | None
    source: str                    # detection | anchor
    scores: dict
    fused: float


@dataclass
class MatchResult:
    status: str                    # found | absent | occluded | uncertain
    box: list | None
    score: float
    method: str
    why: str
    label: str | None = None
    model_score: float | None = None
    cues: dict = field(default_factory=dict)
    candidates: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"status": self.status, "box": self.box, "score": round(self.score, 3), "method": self.method, "why": self.why,
                "label": self.label, "model_score": self.model_score, "cues": {k: (round(v, 3) if isinstance(v, float) else v)
                                                                               for k, v in self.cues.items()}}


def _center(b):
    return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)


def _area(b) -> float:
    return max(1e-9, (b[2] - b[0]) * (b[3] - b[1]))


def _inside(point, polygon) -> bool:
    if not polygon:
        return True
    x, y = point
    inside = False
    n = len(polygon)
    for i in range(n):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / ((y2 - y1) or 1e-12) + x1:
            inside = not inside
    return inside


def _covered(a, b) -> float:
    """Fraction of box a covered by box b."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return 0.0 if w <= 0 or h <= 0 else (w * h) / _area(a)


class HybridMatcher:
    """Fuses the backends. ``backends`` selects which appearance cues are active (for benchmarking)."""

    WEIGHTS = {"histogram": 0.55, "orb": 0.30, "size": 0.15}
    BONUS = {"label": 0.20, "continuity": 0.15}

    def __init__(self, settings: MatchSettings, backends: set[str] | None = None) -> None:
        self.s = settings
        self.backends = backends or {"histogram", "orb", "size", "label", "continuity", "anchor", "background", "relocate"}
        self._frame_feats = (None, None)       # (id of frame, ORB features) cached across objects for one frame

    # ------------------------------------------------------------------ candidate scoring
    def score_crop(self, frame, box, mask, model: ObjectModel, label: str | None, anchor_box) -> dict:
        crop_img, pbox = F.crop(frame, box)
        cmask = F.polygon_mask(mask, frame.shape, pbox) if mask is not None else None
        cues: dict[str, float] = {}
        if model.references:
            if "histogram" in self.backends:
                h = F.color_hist(crop_img, cmask)
                cues["histogram"] = max(F.hist_similarity(h, r.hist) for r in model.references)
            if "orb" in self.backends:
                f = F.orb_features(crop_img)
                inl = max(F.orb_inliers(f, r.orb) for r in model.references)
                cues["orb_inliers"] = float(inl)
                cues["orb"] = min(1.0, inl / 30.0) if inl >= self.s.orb_min_inliers else 0.0
        if "size" in self.backends:
            da = model.desk_area()
            if da:
                cues["size"] = math.exp(-abs(math.log(_area(box) / da)) * 1.5)
        if "label" in self.backends and label:
            cues["label"] = 1.0 if label.lower() in model.labels else 0.0
        if "continuity" in self.backends and anchor_box:
            (cx, cy), (ax, ay) = _center(box), _center(anchor_box)
            cues["continuity"] = max(iou(box, anchor_box), math.exp(-math.hypot(cx - ax, cy - ay) / 0.10))
        return cues

    def fuse(self, cues: dict) -> float:
        num = den = 0.0
        for k, w in self.WEIGHTS.items():
            if k in cues:
                num += w * cues[k]
                den += w
        appearance = num / den if den else 0.0
        bonus = sum(w * cues.get(k, 0.0) for k, w in self.BONUS.items())
        return min(1.0, appearance + bonus) if den else min(1.0, bonus)

    # ------------------------------------------------------------------ decision
    def evaluate(self, frame: np.ndarray, detections: list, model: ObjectModel, anchor_box: list | None = None,
                 background: np.ndarray | None = None, desk_region: list | None = None,
                 exclusions: list | None = None, frame_gray: np.ndarray | None = None) -> MatchResult:
        s = self.s
        exclusions = exclusions or []
        g = frame_gray if frame_gray is not None else F.gray(frame)

        cands: list[Candidate] = []
        for d in detections:
            if d.is_person or d.is_surface or d.area > 0.45:
                continue
            c = _center(d.box)
            if not _inside(c, desk_region) or any(r[0] <= c[0] <= r[2] and r[1] <= c[1] <= r[3] for r in exclusions):
                continue
            cues = self.score_crop(frame, d.box, d.mask, model, d.label, anchor_box)
            if cues.get("size", 1.0) < s.min_size_cue:
                continue    # ~3x larger or smaller than the enrolled object: not the same object at this camera distance
            cands.append(Candidate(d.box, d.label, d.score, "detection", cues, self.fuse(cues)))
        cands.sort(key=lambda c: c.fused, reverse=True)
        best = cands[0] if cands else None
        top = [{"label": c.label, "box": [round(v, 4) for v in c.box], "fused": round(c.fused, 3),
                "cues": {k: round(v, 3) for k, v in c.scores.items()}} for c in cands[:5]]

        if best and best.fused >= s.found_threshold:
            return MatchResult("found", best.box, best.fused, "fusion", self._why(best), best.label, best.model_score,
                               best.scores, top)

        anchor_ncc = bg_ncc = None
        anchor_hit_box = None
        if anchor_box is not None and "anchor" in self.backends and model.anchor_patch is not None:
            anchor_ncc, anchor_hit_box = F.search_template(g, model.anchor_patch, anchor_box)
            if anchor_ncc >= s.anchor_ncc_present and anchor_hit_box is not None:
                cues = {"anchor_ncc": anchor_ncc}
                return MatchResult("found", anchor_hit_box, anchor_ncc, "anchor-template",
                                   f"Mirage did not box it, but the patch at its last location still matches (NCC {anchor_ncc:.2f})",
                                   None, None, cues, top)

        reloc = self._relocate(g, model, desk_region, exclusions) if "relocate" in self.backends else None
        if reloc is not None:
            n, rbox = reloc
            score = min(1.0, n / 25.0)
            return MatchResult("found", rbox, score, "orb-relocalize",
                               f"found by keypoint matching against its reference crops ({n} RANSAC inliers); Mirage gave no matching box",
                               None, None, {"reloc_inliers": float(n), "anchor_ncc": anchor_ncc or 0.0}, top)

        if anchor_box is not None:
            for d in detections:
                if d.is_surface:
                    continue
                cov = _covered(anchor_box, d.box)
                if d.is_person and cov > 0.2:
                    return MatchResult("occluded", None, best.fused if best else 0.0, "occlusion",
                                       f"a {d.label} overlaps the last location", d.label, d.score,
                                       {"coverage": cov, "anchor_ncc": anchor_ncc or 0.0}, top)
                if cov > 0.6 and _area(d.box) > 1.8 * _area(anchor_box) and (best is None or d.box != best.box or best.fused < s.absent_threshold):
                    return MatchResult("occluded", None, best.fused if best else 0.0, "occlusion",
                                       f"a larger {d.label} now covers the last location", d.label, d.score,
                                       {"coverage": cov, "anchor_ncc": anchor_ncc or 0.0}, top)

        if anchor_box is not None and background is not None and "background" in self.backends:
            cur, _ = F.crop(g, anchor_box)
            ref, _ = F.crop(F.gray(background), anchor_box)
            if cur.shape[:2] == ref.shape[:2] and cur.size > 16:
                bg_ncc = F.patch_similarity(cur, ref)
                if bg_ncc >= s.background_ncc_absent and (best is None or best.fused < s.absent_threshold):
                    return MatchResult("absent", None, best.fused if best else 0.0, "background",
                                       f"the empty desk is visible where it was (background NCC {bg_ncc:.2f})",
                                       None, None, {"background_ncc": bg_ncc, "anchor_ncc": anchor_ncc or 0.0}, top)
                if anchor_ncc is not None and anchor_ncc < s.anchor_ncc_present and bg_ncc < 0.45:
                    # neither a clear match nor the empty desk: something is (partly) covering it, or it was replaced
                    return MatchResult("occluded", None, best.fused if best else 0.0, "patch-changed",
                                       f"the last location shows neither the object (NCC {anchor_ncc:.2f}) nor the empty desk "
                                       f"(NCC {bg_ncc:.2f}): covered, partly covered or replaced",
                                       None, None, {"background_ncc": bg_ncc, "anchor_ncc": anchor_ncc}, top)

        if (best is None or best.fused < s.absent_threshold) and (anchor_ncc is None or anchor_ncc < 0.35) and background is None:
            return MatchResult("absent", None, best.fused if best else 0.0, "no-match",
                               "no detection matches and the last location no longer looks like the object (no background reference)",
                               None, None, {"anchor_ncc": anchor_ncc if anchor_ncc is not None else -1.0}, top)

        if anchor_box is None and (best is None or best.fused < s.absent_threshold):
            return MatchResult("absent", None, best.fused if best else 0.0, "no-match", "no detection matches the enrolled appearance",
                               None, None, {}, top)

        return MatchResult("uncertain", best.box if best else None, best.fused if best else 0.0, "uncertain",
                           "weak or conflicting evidence", best.label if best else None, best.model_score if best else None,
                           {"anchor_ncc": anchor_ncc if anchor_ncc is not None else -1.0,
                            "background_ncc": bg_ncc if bg_ncc is not None else -1.0}, top)

    def _relocate(self, g: np.ndarray, model: ObjectModel, desk_region, exclusions):
        refs = [r for r in model.references if r.image is not None and min(r.image.shape[:2]) >= 24]
        if not refs:
            return None
        key = (id(g), g.shape)
        if self._frame_feats[0] != key:
            self._frame_feats = (key, F.frame_keypoints(g))
        ff = self._frame_feats[1]
        best = (0, None)
        for r in refs:
            if r.reloc is None or r.reloc[0] != ff[2]:
                r.reloc = (ff[2], F.ref_keypoints(r.image, ff[2]))
            n, box = F.relocate(ff, r.reloc[1], g.shape, min_inliers=max(12, self.s.orb_min_inliers))
            if n > best[0]:
                best = (n, box)
        if best[1] is None:
            return None
        c = _center(best[1])
        if not _inside(c, desk_region) or any(r[0] <= c[0] <= r[2] and r[1] <= c[1] <= r[3] for r in exclusions):
            return None
        return best

    @staticmethod
    def _why(c: Candidate) -> str:
        parts = []
        for k in ("histogram", "orb", "size", "label", "continuity"):
            if k in c.scores:
                parts.append(f"{k} {c.scores[k]:.2f}")
        return f"{c.label or 'candidate'}: " + ", ".join(parts) + f" -> {c.fused:.2f}"


def update_anchor_patch(model: ObjectModel, frame_gray: np.ndarray, box: list) -> None:
    patch, _ = F.crop(frame_gray, box)
    if patch.shape[0] >= 8 and patch.shape[1] >= 8:
        model.anchor_patch = patch.copy()
        model.anchor_patch_box = list(box)
