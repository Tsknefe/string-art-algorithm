# string_art_ultra_dynamic_v3_ultimate.py
# ULTRA-DYNAMIC v3 ULTIMATE (quality-first, high-res, speed-irrelevant)
#
# Goals (240 nails, single-thread path, photo-like portraits):
#  - Robust face detect: MediaPipe -> HaarCascade fallback
#  - MASTER target at highest planner res; pyramid uses downsample (stable convergence)
#  - Circle mask to remove edge fence / bottom band
#  - Hair/face/background soft masks (ellipse-based, robust for any face)
#  - Guided candidate set (error-driven anchors) -> MUCH better detail than brute 239-per-step
#  - 2-step lookahead (beam over top candidates) to reduce rosettes / striping
#  - Targeted over-dark adaptive weight penalty (eyes/mouth) to prevent "eye holes"
#  - Optional "thick string" simulation (virtual thickness 1-3)
#  - Two-stage overlay: Tone-first pass + Detail-overlay pass (best quality)
#
# Dependencies:
#   pip install numpy opencv-python scikit-image matplotlib mediapipe
# (mediapipe optional; Haar works if mediapipe fails)
#
# Example (highest quality, slow):
#   python .\src\string_art_ultra_dynamic_v3_ultimate.py -i .\input\face.jpg -o .\output\out_8k.png ^
#     --nails 240 --plan 1400 --out 8000 --steps 350000 --crop 1.12 --thick 2 --overlay 1
#
from __future__ import annotations

import argparse
from dataclasses import dataclass
from math import cos, sin, pi
from typing import Dict, Tuple, List, Optional

import numpy as np
import cv2

try:
    import mediapipe as mp  # type: ignore
except Exception:
    mp = None

from skimage.draw import line_aa
from skimage.transform import resize
from skimage.filters import gaussian, sobel


# ============================================================
# Utils
# ============================================================

def normalize01(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    x = x.astype(np.float32)
    mn, mx = float(x.min()), float(x.max())
    if mx - mn < eps:
        return np.zeros_like(x, dtype=np.float32)
    return (x - mn) / (mx - mn)

def rgb2gray(rgb: np.ndarray) -> np.ndarray:
    if rgb.ndim == 2:
        return rgb.astype(np.float32)
    return (0.2989 * rgb[..., 0] + 0.5870 * rgb[..., 1] + 0.1140 * rgb[..., 2]).astype(np.float32)

def safe_read_image(path: str) -> np.ndarray:
    """
    Robust read for jpg/png/jfif etc using cv2 (BGR) -> RGB float32 [0..1]
    """
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgb01 = rgb.astype(np.float32) / 255.0
    return np.clip(rgb01, 0.0, 1.0)

def crop_square(img: np.ndarray, cx: int, cy: int, half: int) -> np.ndarray:
    h, w = img.shape[:2]
    x1 = max(0, cx - half); x2 = min(w, cx + half)
    y1 = max(0, cy - half); y2 = min(h, cy + half)
    crop = img[y1:y2, x1:x2]

    ch, cw = crop.shape[:2]
    side = max(ch, cw)
    out = np.ones((side, side, 3), dtype=np.float32)
    oy = (side - ch) // 2
    ox = (side - cw) // 2
    out[oy:oy + ch, ox:ox + cw] = crop
    return out

def downsample(img: np.ndarray, side: int) -> np.ndarray:
    return resize(img, (side, side), anti_aliasing=True).astype(np.float32)

def apply_clahe_gray01(g01: np.ndarray, clip_limit: float, tile: int) -> np.ndarray:
    g8 = np.clip(g01 * 255.0, 0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(int(tile), int(tile)))
    out = clahe.apply(g8).astype(np.float32) / 255.0
    return normalize01(out)

def gamma_correct(g01: np.ndarray, gamma: float) -> np.ndarray:
    g = np.clip(g01, 0.0, 1.0).astype(np.float32)
    return np.power(g, 1.0 / float(gamma)).astype(np.float32)

def soft_vignette(side: int, r0: float, power: float) -> np.ndarray:
    yy, xx = np.mgrid[0:side, 0:side]
    cx = (side - 1) / 2.0
    cy = (side - 1) / 2.0
    rr = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / (np.sqrt(2) * cx + 1e-8)
    v = np.clip(1.0 - (rr / max(1e-6, r0)) ** power, 0.0, 1.0).astype(np.float32)
    return normalize01(v)

def circle_mask(side: int, r: float = 0.995, blur: float = 3.0) -> np.ndarray:
    yy, xx = np.mgrid[0:side, 0:side]
    c = (side - 1) / 2.0
    rr = np.sqrt((xx - c) ** 2 + (yy - c) ** 2) / (c + 1e-8)
    m = (rr <= r).astype(np.float32)
    m = cv2.GaussianBlur(m, (0, 0), float(blur)).astype(np.float32)
    return normalize01(m)

def build_soft_ellipse_mask(side: int, rx: float, ry: float, cx: float, cy: float, softness: float) -> np.ndarray:
    yy, xx = np.mgrid[0:side, 0:side]
    x = (xx / (side - 1) - cx) / (rx + 1e-8)
    y = (yy / (side - 1) - cy) / (ry + 1e-8)
    r2 = x * x + y * y
    m = np.exp(-np.clip(r2 - 1.0, 0.0, 10.0) / max(1e-6, softness)).astype(np.float32)
    return normalize01(m)


# ============================================================
# Face detect (MediaPipe -> HaarCascade fallback)
# ============================================================

def face_detect_bbox_mediapipe(img_rgb01: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    if mp is None or not hasattr(mp, "solutions"):
        return None
    img_u8 = (img_rgb01 * 255).astype(np.uint8)
    h, w = img_u8.shape[:2]
    mp_fd = mp.solutions.face_detection
    with mp_fd.FaceDetection(model_selection=1, min_detection_confidence=0.5) as fd:
        res = fd.process(img_u8)
        if not res.detections:
            return None
        best = max(res.detections, key=lambda d: float(d.score[0]) if d.score else 0.0)
        b = best.location_data.relative_bounding_box
        x = int(b.xmin * w); y = int(b.ymin * h)
        bw = int(b.width * w); bh = int(b.height * h)
        x = max(0, min(w - 1, x))
        y = max(0, min(h - 1, y))
        bw = max(1, min(w - x, bw))
        bh = max(1, min(h - y, bh))
        return (x, y, bw, bh)

def face_detect_bbox_haar(img_rgb01: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    img_u8 = (img_rgb01 * 255).astype(np.uint8)
    gray = cv2.cvtColor(img_u8, cv2.COLOR_RGB2GRAY)
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.08, minNeighbors=5, minSize=(60, 60))
    if len(faces) == 0:
        return None
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    return (int(x), int(y), int(w), int(h))

def face_detect_bbox(img_rgb01: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    b = face_detect_bbox_mediapipe(img_rgb01)
    if b is not None:
        return b
    return face_detect_bbox_haar(img_rgb01)


# ============================================================
# Nails & AA line cache (+ virtual thickness)
# ============================================================

def circle_nails(side: int, count: int, margin: int = 2) -> np.ndarray:
    c = (side - 1) / 2.0
    r = c - margin
    pts = []
    for k in range(count):
        ang = pi + (2 * pi * k / count)
        x = c + r * cos(ang)
        y = c + r * sin(ang)
        pts.append((int(round(y)), int(round(x))))  # (row, col)
    return np.asarray(pts, dtype=np.int32)

@dataclass
class AALine:
    rr: np.ndarray
    cc: np.ndarray
    val: np.ndarray

class LineCache:
    """
    Cache AA lines between nail pairs.
    Optionally expands line with a small "thickness" footprint (cheap approximation).
    """
    def __init__(self, nails: np.ndarray, side: int, thickness: int = 1):
        self.nails = nails
        self.side = int(side)
        self.thickness = int(max(1, thickness))
        self.cache: Dict[Tuple[int, int], AALine] = {}

        # Offsets for thickness footprint (diamond-ish)
        # thickness=1 -> only center
        # thickness=2 -> +4-neighbors with lower weight
        # thickness=3 -> +8 ring further with even lower weight
        if self.thickness <= 1:
            self._offsets = [(0, 0, 1.00)]
        elif self.thickness == 2:
            self._offsets = [
                (0, 0, 1.00),
                (-1, 0, 0.55), (1, 0, 0.55), (0, -1, 0.55), (0, 1, 0.55),
            ]
        else:
            self._offsets = [
                (0, 0, 1.00),
                (-1, 0, 0.62), (1, 0, 0.62), (0, -1, 0.62), (0, 1, 0.62),
                (-1, -1, 0.35), (-1, 1, 0.35), (1, -1, 0.35), (1, 1, 0.35),
                (-2, 0, 0.22), (2, 0, 0.22), (0, -2, 0.22), (0, 2, 0.22),
            ]

    def get(self, i: int, j: int) -> AALine:
        if i == j:
            return AALine(np.array([], np.int32), np.array([], np.int32), np.array([], np.float32))
        a, b = (i, j) if i < j else (j, i)
        key = (a, b)
        if key in self.cache:
            return self.cache[key]

        p1 = self.nails[a]
        p2 = self.nails[b]
        rr0, cc0, val0 = line_aa(int(p1[0]), int(p1[1]), int(p2[0]), int(p2[1]))
        rr0 = rr0.astype(np.int32)
        cc0 = cc0.astype(np.int32)
        val0 = val0.astype(np.float32)

        if self.thickness <= 1:
            out = AALine(rr0, cc0, val0)
            self.cache[key] = out
            return out

        # Expand with offsets, accumulate weights (keep duplicates max-weight)
        rr_all: List[np.ndarray] = []
        cc_all: List[np.ndarray] = []
        vv_all: List[np.ndarray] = []

        for dr, dc, w in self._offsets:
            rr = rr0 + int(dr)
            cc = cc0 + int(dc)
            ok = (rr >= 0) & (rr < self.side) & (cc >= 0) & (cc < self.side)
            if not np.any(ok):
                continue
            rr_all.append(rr[ok])
            cc_all.append(cc[ok])
            vv_all.append((val0[ok] * float(w)).astype(np.float32))

        rr = np.concatenate(rr_all) if rr_all else rr0
        cc = np.concatenate(cc_all) if cc_all else cc0
        vv = np.concatenate(vv_all) if vv_all else val0

        # Merge duplicates by (rr,cc): keep max vv (approx)
        # This is slow-ish but speed doesn't matter; still keep it somewhat sane.
        key_rc = (rr.astype(np.int64) << 32) | (cc.astype(np.int64) & 0xFFFFFFFF)
        order = np.argsort(key_rc)
        rr = rr[order]; cc = cc[order]; vv = vv[order]; key_rc = key_rc[order]
        # reduce by max
        keep_rr = []
        keep_cc = []
        keep_vv = []
        start = 0
        n = key_rc.size
        while start < n:
            end = start + 1
            mx = float(vv[start])
            while end < n and key_rc[end] == key_rc[start]:
                if float(vv[end]) > mx:
                    mx = float(vv[end])
                end += 1
            keep_rr.append(int(rr[start]))
            keep_cc.append(int(cc[start]))
            keep_vv.append(float(mx))
            start = end

        out = AALine(
            np.asarray(keep_rr, dtype=np.int32),
            np.asarray(keep_cc, dtype=np.int32),
            np.asarray(keep_vv, dtype=np.float32),
        )
        self.cache[key] = out
        return out


# ============================================================
# Center spoke penalty (reduce rosettes / spider web)
# ============================================================

def segment_dist_to_center(p1: np.ndarray, p2: np.ndarray, c: np.ndarray) -> float:
    v = p2 - p1
    w = c - p1
    vv = float(v[0] * v[0] + v[1] * v[1]) + 1e-12
    t = float((w[0] * v[0] + w[1] * v[1]) / vv)
    t = max(0.0, min(1.0, t))
    proj = p1 + t * v
    d = proj - c
    return float(np.sqrt(d[0] * d[0] + d[1] * d[1]))


# ============================================================
# Settings (Ultimate defaults)
# ============================================================

@dataclass
class Settings:
    nails: int = 240
    plan_side: int = 1400
    out_side: int = 8000
    steps_total: int = 350000

    # preprocessing
    clahe_clip: float = 2.6
    clahe_tile: int = 8
    blur_sigma: float = 0.85
    gamma: float = 1.06

    # weights (base)
    w_face: float = 1.00
    w_hair: float = 0.95
    w_bg: float = 0.00008

    w_edge_face: float = 1.35
    w_edge_hair: float = 0.72
    w_land: float = 0.70  # keep lower to prevent eye holes

    vign_r0: float = 0.90
    vign_pow: float = 4.2

    # movement diversity
    min_step_dist: int = 12
    tabu_len: int = 48

    # center penalty
    center_sigma: float = 0.095
    center_penalty: float = 0.92
    center_floor: float = 0.70

    # selection
    topk: int = 36
    anneal_prob: float = 0.24

    # guided candidates
    err_pixels: int = 240
    anchor_k: int = 26
    nei_k: int = 70
    cand_limit: int = 2400

    # lookahead
    beam_k: int = 12
    look2_cand: int = 520
    look2_lambda: float = 0.55

    # alpha schedule
    alpha_start: float = 0.090
    alpha_end: float = 0.0065

    # over-dark penalty
    od_every: int = 180
    od_thr: float = 0.06       # canvas < target - od_thr => over-dark
    od_eye_gain: float = 0.60
    od_all_gain: float = 0.22

    seed: int = 42


# ============================================================
# MASTER target + masks (robust, dynamic)
# ============================================================

def build_master_target_and_masks(work_rgb: np.ndarray, s: Settings):
    side = int(work_rgb.shape[0])

    g = normalize01(rgb2gray(work_rgb))
    g = apply_clahe_gray01(g, clip_limit=s.clahe_clip, tile=s.clahe_tile)
    g = gaussian(g, sigma=s.blur_sigma, preserve_range=True).astype(np.float32)
    g = normalize01(g)
    g = gamma_correct(g, gamma=s.gamma)
    g = normalize01(g)

    edges = normalize01(sobel(gaussian(g, sigma=1.0, preserve_range=True)))

    # Robust ellipse masks: head and face
    head_el = build_soft_ellipse_mask(side, rx=0.56, ry=0.78, cx=0.50, cy=0.45, softness=0.26)
    face_el = build_soft_ellipse_mask(side, rx=0.44, ry=0.58, cx=0.50, cy=0.50, softness=0.22)

    face_m = face_el
    hair_band = np.clip(head_el - face_m, 0.0, 1.0).astype(np.float32)
    hair_band = (hair_band ** 1.6).astype(np.float32)  # select hair, suppress bg
    hair_band = cv2.GaussianBlur(hair_band, (0, 0), 8).astype(np.float32)
    hair_band = normalize01(hair_band)

    bg = np.clip(1.0 - head_el, 0.0, 1.0).astype(np.float32)

    vign = soft_vignette(side, r0=s.vign_r0, power=s.vign_pow)
    cm = circle_mask(side, r=0.995, blur=3.0)

    # Base weights (heavy background suppression)
    W_base = (s.w_bg * (bg ** 1.6) + s.w_hair * hair_band + s.w_face * face_m).astype(np.float32)
    W_base *= (0.32 + 0.68 * vign).astype(np.float32)

    # Apply circle mask to everything
    g *= cm
    edges *= cm
    W_base *= cm
    face_m *= cm
    hair_band *= cm

    # Boost map: separate eyes & mouth proxies (reduce eye dominance)
    yy, xx = np.mgrid[0:side, 0:side]
    nx = xx / (side - 1)
    ny = yy / (side - 1)

    eye_zone = np.exp(-(((nx - 0.5) / 0.18) ** 2 + ((ny - 0.36) / 0.12) ** 2)).astype(np.float32)
    mouth_zone = np.exp(-(((nx - 0.5) / 0.22) ** 2 + ((ny - 0.60) / 0.14) ** 2)).astype(np.float32)

    boost = normalize01(0.35 * eye_zone + 0.85 * mouth_zone).astype(np.float32)
    boost *= face_m

    return g, edges, W_base, face_m, hair_band, boost


def phase_weight(W_base: np.ndarray,
                 edges: np.ndarray,
                 boost: np.ndarray,
                 s: Settings,
                 phase: int,
                 face_m: np.ndarray,
                 hair_band: np.ndarray,
                 land_gain: float) -> np.ndarray:
    """
    phase 0: tone (low edge)
    phase 1: mid edges
    phase 2: details + boost
    """
    W = W_base.copy().astype(np.float32)

    if phase == 0:
        W *= (1.0 + 0.14 * edges * (face_m + 0.70 * hair_band)).astype(np.float32)
    elif phase == 1:
        W *= (1.0 + (0.85 * s.w_edge_face) * edges * face_m).astype(np.float32)
        W *= (1.0 + (0.85 * s.w_edge_hair) * edges * hair_band).astype(np.float32)
    else:
        W *= (1.0 + s.w_edge_face * edges * face_m).astype(np.float32)
        W *= (1.0 + s.w_edge_hair * edges * hair_band).astype(np.float32)
        if land_gain > 1e-9:
            W *= (1.0 + land_gain * boost * face_m).astype(np.float32)

    return np.clip(W, 1e-6, 10.0).astype(np.float32)


# ============================================================
# Optimizer (guided candidates + lookahead + over-dark control)
# ============================================================

class Optim:
    def __init__(self, nails: np.ndarray, s: Settings, side: int, thickness: int = 1):
        self.nails = nails
        self.s = s
        self.side = int(side)

        self.center = np.array([(self.side - 1) / 2.0, (self.side - 1) / 2.0], dtype=np.float32)
        self.radius = (self.side - 1) / 2.0

        self.cache = LineCache(nails=nails, side=self.side, thickness=thickness)

        self.canvas = np.ones((self.side, self.side), dtype=np.float32)
        self.path: List[int] = [0]
        self.tabu: List[int] = []

        self.W: Optional[np.ndarray] = None
        self.resid: Optional[np.ndarray] = None

        self.rng = np.random.default_rng(self.s.seed)

    def _dist_ok(self, a: int, b: int) -> bool:
        if a == b:
            return False
        pa, pb = self.nails[a], self.nails[b]
        dr = int(pa[0]) - int(pb[0])
        dc = int(pa[1]) - int(pb[1])
        return (dr * dr + dc * dc) >= (self.s.min_step_dist * self.s.min_step_dist)

    def _is_tabu(self, b: int) -> bool:
        return b in self.tabu

    def _center_factor(self, a: int, b: int) -> float:
        p1 = self.nails[a].astype(np.float32)
        p2 = self.nails[b].astype(np.float32)
        d = segment_dist_to_center(p1, p2, self.center)
        drel = d / (self.radius + 1e-8)
        sig = float(self.s.center_sigma)
        g = float(np.exp(-(drel * drel) / (2.0 * sig * sig + 1e-12)))
        f = float(1.0 - self.s.center_penalty * g)
        if f < self.s.center_floor:
            f = float(self.s.center_floor)
        return f

    def _alpha_cap(self, step: int, total: int, a0: float, a1: float) -> float:
        t = step / max(1, total)
        return float(a0 + (a1 - a0) * t)

    def _best_alpha(self, rr: np.ndarray, cc: np.ndarray, val: np.ndarray, alpha_cap: float) -> float:
        r = self.resid[rr, cc]
        w = self.W[rr, cc]
        ww = w * w
        num = float(np.sum(ww * r * val))
        den = float(np.sum(ww * val * val)) + 1e-12
        a = num / den
        if a < 0.0:
            return 0.0
        if a > alpha_cap:
            return alpha_cap
        return float(a)

    def _imp_move(self, cur: int, j: int, alpha_cap: float) -> Tuple[float, float]:
        if not self._dist_ok(cur, j) or self._is_tabu(j):
            return 0.0, 0.0
        ln = self.cache.get(cur, j)
        rr, cc, val = ln.rr, ln.cc, ln.val
        if rr.size == 0:
            return 0.0, 0.0

        a = self._best_alpha(rr, cc, val, alpha_cap)
        if a <= 0.0:
            return 0.0, 0.0

        delta = -a * val
        r = self.resid[rr, cc]
        w = self.W[rr, cc]

        before = (w * r) ** 2
        after = (w * (r + delta)) ** 2
        imp = float(np.sum(before - after))

        imp *= self._center_factor(cur, j)
        return imp, a

    def _apply(self, cur: int, j: int, a: float):
        ln = self.cache.get(cur, j)
        rr, cc, val = ln.rr, ln.cc, ln.val
        delta = -a * val

        self.canvas[rr, cc] += delta
        self.resid[rr, cc] += delta

        self.tabu.append(j)
        if len(self.tabu) > self.s.tabu_len:
            self.tabu.pop(0)

        self.path.append(j)

    def _candidate_js(self, cur: int) -> List[int]:
        """
        Build candidate nails based on highest weighted residual pixels -> nearest anchor nails -> neighbors.
        """
        assert self.resid is not None and self.W is not None

        err = np.abs(self.resid) * self.W
        k = int(max(64, self.s.err_pixels))

        flat = err.ravel()
        if k >= flat.size:
            idx = np.arange(flat.size)
        else:
            idx = np.argpartition(flat, -k)[-k:]
        ys, xs = np.unravel_index(idx, err.shape)

        # nearest nail for each high-error pixel
        anchors = []
        nails_r = self.nails[:, 0].astype(np.int32)
        nails_c = self.nails[:, 1].astype(np.int32)

        for y, x in zip(ys.tolist(), xs.tolist()):
            d2 = (nails_r - int(y)) * (nails_r - int(y)) + (nails_c - int(x)) * (nails_c - int(x))
            anchors.append(int(np.argmin(d2)))

        if len(anchors) == 0:
            return [j for j in range(len(self.nails)) if j != cur]

        vals, counts = np.unique(np.asarray(anchors, dtype=np.int32), return_counts=True)
        order = np.argsort(-counts)
        anchors = vals[order][:int(self.s.anchor_k)].tolist()

        cand = set()
        for a in anchors:
            # nearest neighbors to this anchor in nail space
            d2 = (nails_r - nails_r[a]) * (nails_r - nails_r[a]) + (nails_c - nails_c[a]) * (nails_c - nails_c[a])
            nnk = int(min(self.s.nei_k, len(self.nails)))
            nn = np.argpartition(d2, nnk - 1)[:nnk]
            for j in nn.tolist():
                j = int(j)
                if j != cur:
                    cand.add(j)

        cand = list(cand)
        if len(cand) > int(self.s.cand_limit):
            # keep deterministic subset
            cand = cand[:int(self.s.cand_limit)]
        return cand

    def run(self,
            target: np.ndarray,
            W: np.ndarray,
            steps: int,
            a0: float,
            a1: float,
            label: str,
            boost: Optional[np.ndarray] = None,
            verbose_every: int = 1200):

        self.W = W.astype(np.float32)
        self.resid = (self.canvas - target.astype(np.float32)).astype(np.float32)

        fails = 0
        for step in range(1, steps + 1):
            cur = int(self.path[-1])
            alpha_cap = self._alpha_cap(step, steps, a0, a1)

            cand_js = self._candidate_js(cur)
            scored: List[Tuple[float, int, float]] = []

            for j in cand_js:
                if j == cur:
                    continue
                imp, a = self._imp_move(cur, int(j), alpha_cap)
                if imp > 0.0:
                    scored.append((imp, int(j), a))

            if not scored:
                fails += 1
                if fails >= 420:
                    break
                if fails % 70 == 0 and len(self.tabu) > 0:
                    self.tabu = self.tabu[len(self.tabu) // 2:]
                continue

            fails = 0
            scored.sort(key=lambda x: x[0], reverse=True)

            # Anneal: random pick among topK sometimes
            if self.rng.random() < self.s.anneal_prob:
                K = min(int(self.s.topk), len(scored))
                pick = int(self.rng.integers(0, K))
                j_best, a_best = scored[pick][1], scored[pick][2]
            else:
                j_best, a_best = scored[0][1], scored[0][2]

            # 2-step lookahead over top beam (quality booster)
            beam = scored[:min(int(self.s.beam_k), len(scored))]
            best_score = -1e30
            best_j, best_a = j_best, a_best

            for imp1, j1, a1 in beam:
                # simulate apply to resid only
                ln = self.cache.get(cur, j1)
                rr, cc, val = ln.rr, ln.cc, ln.val
                delta = -a1 * val
                self.resid[rr, cc] += delta

                # second-step best improvement with restricted candidates
                cand2 = self._candidate_js(j1)
                if len(cand2) > int(self.s.look2_cand):
                    cand2 = cand2[:int(self.s.look2_cand)]

                imp2_best = 0.0
                for j2 in cand2:
                    if j2 == j1:
                        continue
                    imp2, _ = self._imp_move(j1, int(j2), alpha_cap)
                    if imp2 > imp2_best:
                        imp2_best = imp2

                # undo simulation
                self.resid[rr, cc] -= delta

                score = float(imp1) + float(self.s.look2_lambda) * float(imp2_best)
                if score > best_score:
                    best_score = score
                    best_j, best_a = j1, a1

            self._apply(cur, best_j, best_a)

            # Over-dark adaptive penalty (targeted)
            if self.s.od_every > 0 and (step % int(self.s.od_every) == 0):
                od_thr = float(self.s.od_thr)
                over = (self.canvas < (target - od_thr)).astype(np.float32)

                if np.any(over > 0):
                    # 1) targeted: boost areas (eyes/mouth proxy)
                    if boost is not None:
                        b = np.clip(boost, 0.0, 1.0).astype(np.float32)
                        eye_over = over * b
                        if np.any(eye_over > 0):
                            eye_over = cv2.GaussianBlur(eye_over, (0, 0), 2).astype(np.float32)
                            self.W *= (1.0 - float(self.s.od_eye_gain) * eye_over).astype(np.float32)

                    # 2) general mild damping
                    over = cv2.GaussianBlur(over, (0, 0), 2).astype(np.float32)
                    self.W *= (1.0 - float(self.s.od_all_gain) * over).astype(np.float32)

                    self.W = np.clip(self.W, 1e-6, 10.0).astype(np.float32)

            if verbose_every > 0 and (step % int(verbose_every) == 0):
                wr = self.W * self.resid
                loss = float(np.sum(wr * wr))
                print(f"[{label}] step={step:7d}/{steps} loss={loss:.2f} cap={alpha_cap:.5f} cand={len(cand_js)}")

        wr = self.W * self.resid
        loss = float(np.sum(wr * wr))
        print(f"[{label}] done loss={loss:.2f} moves={len(self.path)-1}")


# ============================================================
# Pipeline helpers
# ============================================================

def pyramid_sides(plan_side: int) -> List[int]:
    """
    Quality-stable pyramid:
      L1 ~ 460-520, L2 ~ 900-ish, L3 = plan_side
    """
    ps = int(plan_side)
    l1 = 460
    l2 = 900
    if ps < 900:
        # small plan -> 2 levels
        return [min(520, ps), ps]
    return [l1, l2, ps]

def split_steps(total: int, levels: int) -> List[int]:
    """
    Steps split per level (more steps at higher res).
    """
    total = int(total)
    if levels == 2:
        a = int(total * 0.35)
        b = total - a
        return [a, b]
    # 3 levels
    a = int(total * 0.22)
    b = int(total * 0.33)
    c = total - a - b
    return [a, b, c]

def split_phases(steps_lvl: int) -> Tuple[int, int, int]:
    """
    3 phases: tone / mid-edge / detail
    """
    s = int(steps_lvl)
    p0 = int(s * 0.40)
    p1 = int(s * 0.32)
    p2 = s - p0 - p1
    return p0, p1, p2


# ============================================================
# Main
# ============================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-i", required=True, help="input image path")
    ap.add_argument("-o", default="output.png", help="output path (PNG recommended)")
    ap.add_argument("--nails", type=int, default=240)
    ap.add_argument("--plan", type=int, default=1400, help="planner (master) resolution")
    ap.add_argument("--out", type=int, default=8000, help="output render resolution")
    ap.add_argument("--steps", type=int, default=350000, help="total steps (quality)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--crop", type=float, default=1.12, help="face bbox expansion")
    ap.add_argument("--thick", type=int, default=2, help="virtual string thickness: 1..3")
    ap.add_argument("--overlay", type=int, default=1, help="two-stage overlay (1=yes, 0=no)")
    args = ap.parse_args()

    s = Settings(
        nails=int(args.nails),
        plan_side=int(args.plan),
        out_side=int(args.out),
        steps_total=int(args.steps),
        seed=int(args.seed),
    )

    img = safe_read_image(args.i)

    bbox = face_detect_bbox(img)
    if bbox is None:
        print("[WARN] Face not detected (MediaPipe+Haar failed). Using center crop.")
        h, w = img.shape[:2]
        cx, cy = w // 2, h // 2
        half = int(min(h, w) * 0.50 * float(args.crop))
    else:
        x, y, bw, bh = bbox
        cx = x + bw // 2
        cy = y + bh // 2
        half = int(0.50 * max(bw, bh) * float(args.crop))

    sq = crop_square(img, cx, cy, half)

    # MASTER target at plan_side
    plan_rgb = downsample(sq, s.plan_side)
    gM, eM, WbM, faceM, hairM, boostM = build_master_target_and_masks(plan_rgb, s)

    # Pyramid setup
    pyr = pyramid_sides(s.plan_side)
    steps_lv = split_steps(s.steps_total, len(pyr))
    print(f"[ULTIMATE v3] nails={s.nails} plan={s.plan_side} out={s.out_side} steps={s.steps_total} thick={int(args.thick)} overlay={int(args.overlay)}")
    print(f"[Pyramid] sides={pyr} steps={steps_lv}")

    # Two-stage overlay:
    #   Stage A (Tone-first): low landmark, slightly gentler edges to lock tones
    #   Stage B (Detail overlay): stronger edges + landmarks, but smaller alpha to avoid ruining tones
    overlay_on = bool(int(args.overlay) != 0)
    stageA_ratio = 0.60 if overlay_on else 1.00
    stageA_steps_total = int(round(s.steps_total * stageA_ratio))
    stageB_steps_total = s.steps_total - stageA_steps_total

    def run_stage(stage_name: str,
                  steps_total: int,
                  land_gain: float,
                  edge_boost_scale: float,
                  alpha_scale: float,
                  init_canvas: Optional[np.ndarray]) -> Tuple[np.ndarray, List[int]]:
        if steps_total <= 0:
            assert init_canvas is not None
            return init_canvas, [0]

        steps_lv_stage = split_steps(steps_total, len(pyr))
        print(f"[{stage_name}] steps_total={steps_total} per_level={steps_lv_stage} land_gain={land_gain:.3f} edge_scale={edge_boost_scale:.3f} alpha_scale={alpha_scale:.3f}")

        opt: Optional[Optim] = None
        last_canvas: Optional[np.ndarray] = init_canvas
        last_path: List[int] = [0]

        for li, side in enumerate(pyr):
            side = int(side)
            steps_lvl = int(steps_lv_stage[li])

            g = downsample(gM, side)
            edges = downsample(eM, side)
            W_base = downsample(WbM, side)
            face_m = downsample(faceM, side)
            hair_band = downsample(hairM, side)
            boost = downsample(boostM, side)

            p0, p1, p2 = split_phases(steps_lvl)

            # Targets for phases
            g_tone = normalize01(gaussian(g, sigma=2.8, preserve_range=True).astype(np.float32))
            g_mid = normalize01(gaussian(g, sigma=1.3, preserve_range=True).astype(np.float32))

            # Weights for phases (edge scale can be stronger in detail stage)
            # Slight edge scaling is achieved by scaling 'edges' itself (safe & simple)
            edges_scaled = np.clip(edges * float(edge_boost_scale), 0.0, 1.0).astype(np.float32)

            W0 = phase_weight(W_base, edges_scaled, boost, s, phase=0, face_m=face_m, hair_band=hair_band, land_gain=0.0)
            W1 = phase_weight(W_base, edges_scaled, boost, s, phase=1, face_m=face_m, hair_band=hair_band, land_gain=0.0)
            W2 = phase_weight(W_base, edges_scaled, boost, s, phase=2, face_m=face_m, hair_band=hair_band, land_gain=float(land_gain))

            nails = circle_nails(side, s.nails, margin=2)

            if opt is None:
                opt = Optim(nails=nails, s=s, side=side, thickness=int(args.thick))
                if last_canvas is not None:
                    # initialize at current scale
                    opt.canvas = np.clip(downsample(last_canvas, side), 0.0, 1.0).astype(np.float32)
                    opt.path = [0]
                    opt.tabu = []
            else:
                # carry canvas forward to this level
                opt = Optim(nails=nails, s=s, side=side, thickness=int(args.thick))
                if last_canvas is not None:
                    opt.canvas = np.clip(downsample(last_canvas, side), 0.0, 1.0).astype(np.float32)
                opt.path = [0]
                opt.tabu = []

            # alpha schedule: stronger at lower levels, scaled per stage
            lvl_scale = 1.22 if li < len(pyr) - 1 else 1.00
            a0 = float(s.alpha_start) * float(lvl_scale) * float(alpha_scale)
            a1 = float(s.alpha_end) * float(alpha_scale)

            print(f"[{stage_name}] Level {li+1}/{len(pyr)} side={side} steps={steps_lvl} alpha=({a0:.5f}->{a1:.5f})")

            # Tone-first stage: spend more on tone & mid, less on detail
            # Detail stage: spend mostly on detail
            if stage_name.lower().startswith("tone"):
                # Run all three, but detail phase is shorter in low levels already
                opt.run(g_tone, W0, p0, a0, max(a1, a0 * 0.55), f"{stage_name}-L{li+1}-TONE", boost=boost, verbose_every=1600)
                opt.run(g_mid,  W1, p1, max(a1, a0 * 0.70), max(a1, a0 * 0.40), f"{stage_name}-L{li+1}-EDGE", boost=boost, verbose_every=1600)
                opt.run(g,      W2, p2, max(a1, a0 * 0.55), a1,               f"{stage_name}-L{li+1}-DETAIL", boost=boost, verbose_every=1600)
            else:
                # Detail overlay: reduce tone/mid and focus on details
                # still keep a small tone phase for stability
                p0d = max(500, int(p0 * 0.18))
                p1d = max(600, int(p1 * 0.22))
                p2d = steps_lvl - p0d - p1d
                opt.run(g_tone, W0, p0d, a0, max(a1, a0 * 0.55), f"{stage_name}-L{li+1}-TONE", boost=boost, verbose_every=2000)
                opt.run(g_mid,  W1, p1d, max(a1, a0 * 0.70), max(a1, a0 * 0.40), f"{stage_name}-L{li+1}-EDGE", boost=boost, verbose_every=2000)
                opt.run(g,      W2, p2d, max(a1, a0 * 0.55), a1,               f"{stage_name}-L{li+1}-DETAIL", boost=boost, verbose_every=2000)

            last_canvas = opt.canvas
            last_path = opt.path

        assert last_canvas is not None
        return last_canvas, last_path

    # Stage A: Tone-first
    canvasA, pathA = run_stage(
        stage_name="TONEPASS",
        steps_total=stageA_steps_total,
        land_gain=0.0,           # no landmark in tone pass
        edge_boost_scale=0.92,   # gentler edges to lock tones
        alpha_scale=1.00,        # normal alpha
        init_canvas=None,
    )

    # Stage B: Detail overlay
    if overlay_on and stageB_steps_total > 0:
        canvasB, pathB = run_stage(
            stage_name="DETAILPASS",
            steps_total=stageB_steps_total,
            land_gain=s.w_land,    # enable landmark/boost
            edge_boost_scale=1.18, # stronger edges for detail
            alpha_scale=0.78,      # smaller alpha to avoid ruining tones
            init_canvas=canvasA,
        )
        final_canvas = canvasB
        final_path = pathB
    else:
        final_canvas = canvasA
        final_path = pathA

    # Render to out_side
    out_img = np.clip(final_canvas, 0.0, 1.0)
    out_img = resize(out_img, (s.out_side, s.out_side), anti_aliasing=True).astype(np.float32)
    out8 = (np.clip(out_img, 0.0, 1.0) * 255.0).astype(np.uint8)

    ok = cv2.imwrite(args.o, out8)
    if not ok:
        raise RuntimeError(f"cv2.imwrite failed: {args.o}")
    print(f"[Saved] {args.o}")

    try:
        txt_path = args.o.rsplit(".", 1)[0] + "_order.txt"
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write("-".join(map(str, final_path)))
        print(f"[Saved] {txt_path}")
    except Exception as e:
        print("[WARN] order save failed:", e)


if __name__ == "__main__":
    main()
