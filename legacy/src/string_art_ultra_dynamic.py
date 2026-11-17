# string_art_ultra_dynamic.py
# ULTRA-DYNAMIC String Art Portrait (works on many faces)
# - Auto face detect + align (eye line horizontal)
# - Dynamic region weights: face / hair+head / background
# - Multi-scale 3-phase optimization (tones -> edges -> details)
# - Top-K stochastic choice + optional lookahead (escape rosettes)
# - True 8-bit grayscale PNG output
#
# Install:
#   pip install numpy opencv-python mediapipe scikit-image matplotlib
#
# Run:
#   python .\src\string_art_ultra_dynamic.py -i .\input\face.jpeg -o .\output\out.png --nails 240 --work 640 --out 2600 --steps 18000
#
from __future__ import annotations

import argparse
from dataclasses import dataclass
from math import cos, sin, pi, atan2
from typing import Dict, Tuple, List, Optional

import numpy as np
import cv2
import matplotlib.image as mpimg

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
    img = mpimg.imread(path)
    if img.dtype != np.float32 and img.dtype != np.float64:
        img = img.astype(np.float32)
    if np.any(img > 2.0):
        img = img / 255.0
    if img.ndim == 2:
        img = np.stack([img, img, img], axis=-1)
    return np.clip(img[..., :3].astype(np.float32), 0.0, 1.0)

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

def build_soft_ellipse_mask(side: int, rx: float, ry: float, cx: float, cy: float, softness: float) -> np.ndarray:
    yy, xx = np.mgrid[0:side, 0:side]
    x = (xx / (side - 1) - cx) / (rx + 1e-8)
    y = (yy / (side - 1) - cy) / (ry + 1e-8)
    r2 = x * x + y * y
    m = np.exp(-np.clip(r2 - 1.0, 0.0, 10.0) / max(1e-6, softness)).astype(np.float32)
    return normalize01(m)

def downsample(img: np.ndarray, side: int) -> np.ndarray:
    return resize(img, (side, side), anti_aliasing=True).astype(np.float32)


# ============================================================
# MediaPipe: face detect + mesh + segmentation
# ============================================================

_FACE_OVAL = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
    397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109
]

# Eye landmarks (approx)
_LEFT_EYE = [33, 133]
_RIGHT_EYE = [362, 263]

def face_detect_bbox(img_rgb01: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    if mp is None or not hasattr(mp, "solutions"):
        return None
    img_bgr = (img_rgb01[..., ::-1] * 255).astype(np.uint8)
    h, w = img_bgr.shape[:2]
    mp_fd = mp.solutions.face_detection
    with mp_fd.FaceDetection(model_selection=1, min_detection_confidence=0.5) as fd:
        res = fd.process(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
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

def facemesh_face_mask_and_keypoints(img_rgb01: np.ndarray, side: int) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[Tuple[Tuple[float,float], Tuple[float,float]]]]:
    """
    Returns:
      face_mask [0..1], landmark_boost [0..1], (left_eye_xy, right_eye_xy) in normalized coords
    """
    if mp is None or not hasattr(mp, "solutions"):
        return None, None, None

    img_bgr = (img_rgb01[..., ::-1] * 255).astype(np.uint8)
    mp_fm = mp.solutions.face_mesh

    with mp_fm.FaceMesh(static_image_mode=True, max_num_faces=1, refine_landmarks=True,
                        min_detection_confidence=0.5) as fm:
        res = fm.process(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        if not res.multi_face_landmarks:
            return None, None, None
        lm = res.multi_face_landmarks[0].landmark

        # face mask polygon
        pts = []
        for idx in _FACE_OVAL:
            x = int(np.clip(lm[idx].x * (side - 1), 0, side - 1))
            y = int(np.clip(lm[idx].y * (side - 1), 0, side - 1))
            pts.append([x, y])
        pts = np.array(pts, dtype=np.int32)

        face = np.zeros((side, side), dtype=np.float32)
        cv2.fillConvexPoly(face, pts, 1.0)
        face = cv2.GaussianBlur(face, (0, 0), 18).astype(np.float32)
        face = normalize01(face)

        # landmark boost (eyes, mouth, nose)
        key_ids = [468, 473, 33, 263, 159, 386, 1, 13, 14, 61, 291]
        boost = np.zeros((side, side), dtype=np.float32)
        for idx in key_ids:
            x = int(np.clip(lm[idx].x * (side - 1), 0, side - 1))
            y = int(np.clip(lm[idx].y * (side - 1), 0, side - 1))
            boost[y, x] = 1.0
        boost = cv2.GaussianBlur(boost, (0, 0), 20).astype(np.float32)
        boost = normalize01(boost)

        # eye points for alignment
        le = ((lm[_LEFT_EYE[0]].x + lm[_LEFT_EYE[1]].x) * 0.5, (lm[_LEFT_EYE[0]].y + lm[_LEFT_EYE[1]].y) * 0.5)
        re = ((lm[_RIGHT_EYE[0]].x + lm[_RIGHT_EYE[1]].x) * 0.5, (lm[_RIGHT_EYE[0]].y + lm[_RIGHT_EYE[1]].y) * 0.5)

        return face, boost, (le, re)

def selfie_segmentation_mask(img_rgb01: np.ndarray, side: int) -> Optional[np.ndarray]:
    """
    Person segmentation. Not perfect for hair, but great to suppress background dynamically.
    """
    if mp is None or not hasattr(mp, "solutions"):
        return None
    img_bgr = (img_rgb01[..., ::-1] * 255).astype(np.uint8)
    mp_seg = mp.solutions.selfie_segmentation
    with mp_seg.SelfieSegmentation(model_selection=1) as seg:
        res = seg.process(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        if res.segmentation_mask is None:
            return None
        m = res.segmentation_mask.astype(np.float32)
        # resize to side if needed
        if m.shape[0] != side or m.shape[1] != side:
            m = resize(m, (side, side), anti_aliasing=True).astype(np.float32)
        m = cv2.GaussianBlur(m, (0, 0), 6).astype(np.float32)
        return normalize01(m)


# ============================================================
# Alignment
# ============================================================

def rotate_about_center(img: np.ndarray, angle_deg: float) -> np.ndarray:
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), float(angle_deg), 1.0)
    out = cv2.warpAffine((img * 255).astype(np.uint8), M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    return (out.astype(np.float32) / 255.0)

def auto_align_by_eyes(sq_rgb01: np.ndarray) -> np.ndarray:
    """
    Align face so eye line is horizontal (if facemesh available).
    """
    if mp is None:
        return sq_rgb01
    side = 420
    small = downsample(sq_rgb01, side)
    face_m, _boost, eyes = facemesh_face_mask_and_keypoints(small, side)
    if eyes is None:
        return sq_rgb01
    (lex, ley), (rex, rey) = eyes
    dx = (rex - lex)
    dy = (rey - ley)
    ang = atan2(dy, dx) * 180.0 / pi
    # rotate opposite to align
    return rotate_about_center(sq_rgb01, -ang)


# ============================================================
# Nails & AA line cache
# ============================================================

def circle_nails(side: int, count: int, margin: int = 2) -> np.ndarray:
    c = (side - 1) / 2.0
    r = c - margin
    pts = []
    for k in range(count):
        ang = pi + (2 * pi * k / count)
        x = c + r * cos(ang)
        y = c + r * sin(ang)
        pts.append((int(round(y)), int(round(x))))
    return np.asarray(pts, dtype=np.int32)

@dataclass
class AALine:
    rr: np.ndarray
    cc: np.ndarray
    val: np.ndarray

class LineCache:
    def __init__(self, nails: np.ndarray):
        self.nails = nails
        self.cache: Dict[Tuple[int, int], AALine] = {}

    def get(self, i: int, j: int) -> AALine:
        if i == j:
            return AALine(np.array([], np.int32), np.array([], np.int32), np.array([], np.float32))
        a, b = (i, j) if i < j else (j, i)
        key = (a, b)
        if key in self.cache:
            return self.cache[key]
        p1 = self.nails[a]; p2 = self.nails[b]
        rr, cc, val = line_aa(int(p1[0]), int(p1[1]), int(p2[0]), int(p2[1]))
        out = AALine(rr.astype(np.int32), cc.astype(np.int32), val.astype(np.float32))
        self.cache[key] = out
        return out


# ============================================================
# Center spoke penalty (smooth)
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
# Settings
# ============================================================

@dataclass
class Settings:
    nails: int = 240
    out_side: int = 2600
    work_side: int = 640
    steps: int = 18000

    # preprocessing (dynamic-ish defaults)
    clahe_clip: float = 2.4
    clahe_tile: int = 8
    blur_sigma: float = 0.90
    gamma: float = 1.08

    # region weights (auto-balanced inside code)
    w_face: float = 1.00
    w_hair: float = 0.60
    w_bg: float = 0.0005

    # detail weights
    w_edge_face: float = 1.15
    w_edge_hair: float = 0.55
    w_land: float = 1.10

    # vignette
    vign_r0: float = 0.86
    vign_pow: float = 4.8

    # movement constraints
    min_step_dist: int = 10
    tabu_len: int = 26

    # center penalty
    center_sigma: float = 0.12
    center_penalty: float = 0.78
    center_floor: float = 0.62

    # optimization choices
    topk: int = 14           # evaluate best among all, but pick from topk sometimes
    anneal_prob: float = 0.12
    lookahead: bool = True   # light lookahead
    lookahead_k: int = 8

    # alpha schedule
    alpha_start: float = 0.10
    alpha_end: float = 0.018

    # pyramid
    pyr_sides: Tuple[int, int] = (420, 640)
    pyr_steps_ratio: Tuple[float, float] = (0.40, 0.60)
    phase_ratio: Tuple[float, float, float] = (0.40, 0.35, 0.25)

    seed: int = 42


# ============================================================
# Optimizer
# ============================================================

class Optim:
    def __init__(self, nails: np.ndarray, s: Settings, side: int):
        self.nails = nails
        self.s = s
        self.side = int(side)
        self.cache = LineCache(nails)

        self.center = np.array([(self.side - 1) / 2.0, (self.side - 1) / 2.0], dtype=np.float32)
        self.radius = (self.side - 1) / 2.0

        self.canvas = np.ones((self.side, self.side), dtype=np.float32)
        self.path: List[int] = [0]
        self.tabu: List[int] = []

        self.W: Optional[np.ndarray] = None
        self.resid: Optional[np.ndarray] = None
        self.loss: float = 0.0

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
        wr = self.W * self.resid
        self.loss = float(np.sum(wr * wr))

    def _lookahead_score(self, cur: int, cand: List[Tuple[float,int,float]], alpha_cap: float) -> Tuple[int,float]:
        # small 1-step lookahead on top K
        best_j, best_a = cand[0][1], cand[0][2]
        best_score = cand[0][0]
        K = min(self.s.lookahead_k, len(cand))

        canvas0 = self.canvas
        resid0 = self.resid

        for idx in range(K):
            imp1, j, a1 = cand[idx]
            if imp1 <= 0:
                continue
            ln1 = self.cache.get(cur, j)
            rr1, cc1, val1 = ln1.rr, ln1.cc, ln1.val
            delta1 = -a1 * val1

            # virtual
            canvas_tmp = canvas0.copy()
            resid_tmp = resid0.copy()
            canvas_tmp[rr1, cc1] += delta1
            resid_tmp[rr1, cc1] += delta1

            self.canvas = canvas_tmp
            self.resid = resid_tmp

            best2 = 0.0
            for k in range(len(self.nails)):
                if k == j:
                    continue
                imp2, _a2 = self._imp_move(j, k, alpha_cap)
                if imp2 > best2:
                    best2 = imp2

            # restore
            self.canvas = canvas0
            self.resid = resid0

            score = imp1 + 0.55 * best2
            if score > best_score:
                best_score = score
                best_j, best_a = j, a1

        return best_j, best_a

    def run(self, target: np.ndarray, W: np.ndarray, steps: int, a0: float, a1: float, label: str):
        self.W = W.astype(np.float32)
        self.resid = (self.canvas - target.astype(np.float32)).astype(np.float32)
        wr = self.W * self.resid
        self.loss = float(np.sum(wr * wr))

        fails = 0
        for step in range(1, steps + 1):
            cur = self.path[-1]
            alpha_cap = self._alpha_cap(step, steps, a0, a1)

            scored: List[Tuple[float,int,float]] = []
            for j in range(len(self.nails)):
                if j == cur:
                    continue
                imp, a = self._imp_move(cur, j, alpha_cap)
                if imp > 0:
                    scored.append((imp, j, a))

            if not scored:
                fails += 1
                if fails >= 220:
                    break
                if fails % 40 == 0 and len(self.tabu) > 0:
                    self.tabu = self.tabu[len(self.tabu)//2:]
                continue

            fails = 0
            scored.sort(key=lambda x: x[0], reverse=True)

            # choose
            if self.s.lookahead:
                j_best, a_best = self._lookahead_score(cur, scored, alpha_cap)
            else:
                j_best, a_best = scored[0][1], scored[0][2]

            # anneal: sometimes random from topk to avoid rosettes
            if self.rng.random() < self.s.anneal_prob:
                K = min(self.s.topk, len(scored))
                pick = int(self.rng.integers(0, K))
                j_best, a_best = scored[pick][1], scored[pick][2]

            self._apply(cur, j_best, a_best)

            if step % 300 == 0:
                print(f"[{label}] step={step:5d}/{steps} loss={self.loss:.2f} cap={alpha_cap:.4f}")

        print(f"[{label}] done loss={self.loss:.2f} moves={len(self.path)-1}")


# ============================================================
# Dynamic weights builder (the key!)
# ============================================================

def build_dynamic_targets_and_weights(work_rgb: np.ndarray, s: Settings) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    side = work_rgb.shape[0]

    g = normalize01(rgb2gray(work_rgb))
    g = apply_clahe_gray01(g, clip_limit=s.clahe_clip, tile=s.clahe_tile)
    g = gaussian(g, sigma=s.blur_sigma, preserve_range=True).astype(np.float32)
    g = normalize01(g)
    g = gamma_correct(g, gamma=s.gamma)
    g = normalize01(g)

    edges = normalize01(sobel(gaussian(g, sigma=1.0, preserve_range=True)))

    face_fm, boost, _eyes = facemesh_face_mask_and_keypoints(work_rgb, side)
    if boost is None:
        boost = np.zeros((side, side), dtype=np.float32)

    # Head/face ellipses as fallback structure
    head_el = build_soft_ellipse_mask(side, rx=0.56, ry=0.75, cx=0.50, cy=0.46, softness=0.26)
    face_el = build_soft_ellipse_mask(side, rx=0.44, ry=0.58, cx=0.50, cy=0.50, softness=0.22)

    if face_fm is None:
        face_m = face_el
    else:
        face_m = normalize01(0.50 * face_fm + 0.50 * face_el)

    hair_band = np.clip(head_el - face_m, 0.0, 1.0).astype(np.float32)
    hair_band = normalize01(cv2.GaussianBlur(hair_band, (0, 0), 8).astype(np.float32))

    # Selfie segmentation to suppress background dynamically (best generalization)
    seg = selfie_segmentation_mask(work_rgb, side)
    if seg is not None:
        # seg ~ person mask. Use it to reduce background weight strongly.
        person = normalize01(seg)
        # hair/head should be inside person; background is (1-person)
        bg = np.clip(1.0 - person, 0.0, 1.0).astype(np.float32)
        # strengthen head region inside person
        head_el = normalize01(head_el * (0.70 + 0.30 * person))
        hair_band = normalize01(hair_band * (0.70 + 0.30 * person))
    else:
        bg = np.clip(1.0 - head_el, 0.0, 1.0).astype(np.float32)

    vign = soft_vignette(side, r0=s.vign_r0, power=s.vign_pow)

    # Dynamic auto-balance: if edge energy in hair is high -> boost w_hair a bit
    hair_edge_energy = float(np.mean(edges * hair_band))
    face_edge_energy = float(np.mean(edges * face_m))
    ratio = hair_edge_energy / max(1e-6, face_edge_energy)
    w_hair = float(np.clip(s.w_hair * (0.85 + 0.50 * ratio), 0.35, 0.95))

    # Background weight: if background edges are high -> reduce bg further
    bg_edge_energy = float(np.mean(edges * bg))
    w_bg = float(np.clip(s.w_bg * (0.70 if bg_edge_energy > 0.20 else 1.0), 1e-5, 0.002))

    # Build W_base
    W_base = (w_bg * bg + w_hair * hair_band + s.w_face * face_m).astype(np.float32)
    W_base *= (0.30 + 0.70 * vign).astype(np.float32)

    # store face/hair in boost (for later phase weights)
    return g, W_base, edges, boost


def phase_weight(W_base: np.ndarray, edges: np.ndarray, boost: np.ndarray, s: Settings, phase: int, face_m: np.ndarray, hair_band: np.ndarray) -> np.ndarray:
    W = W_base.copy()
    if phase == 0:
        W *= (1.0 + 0.18 * edges * (face_m + 0.70 * hair_band)).astype(np.float32)
    elif phase == 1:
        W *= (1.0 + s.w_edge_face * edges * face_m).astype(np.float32)
        W *= (1.0 + s.w_edge_hair * edges * hair_band).astype(np.float32)
    else:
        W *= (1.0 + s.w_edge_face * edges * face_m).astype(np.float32)
        W *= (1.0 + 0.65 * s.w_edge_hair * edges * hair_band).astype(np.float32)
        W *= (1.0 + s.w_land * boost * face_m).astype(np.float32)
    return W.astype(np.float32)


def rebuild_face_hair_masks(work_rgb: np.ndarray, side: int) -> Tuple[np.ndarray, np.ndarray]:
    face_fm, _boost, _eyes = facemesh_face_mask_and_keypoints(work_rgb, side)
    head_el = build_soft_ellipse_mask(side, rx=0.56, ry=0.75, cx=0.50, cy=0.46, softness=0.26)
    face_el = build_soft_ellipse_mask(side, rx=0.44, ry=0.58, cx=0.50, cy=0.50, softness=0.22)
    if face_fm is None:
        face_m = face_el
    else:
        face_m = normalize01(0.50 * face_fm + 0.50 * face_el)
    hair_band = np.clip(head_el - face_m, 0.0, 1.0).astype(np.float32)
    hair_band = normalize01(cv2.GaussianBlur(hair_band, (0, 0), 8).astype(np.float32))
    return face_m, hair_band


# ============================================================
# Main
# ============================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-i", required=True)
    ap.add_argument("-o", default="output.png")
    ap.add_argument("--nails", type=int, default=240)
    ap.add_argument("--work", type=int, default=640)
    ap.add_argument("--out", type=int, default=2600)
    ap.add_argument("--steps", type=int, default=18000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--crop", type=float, default=1.35)
    ap.add_argument("--no-lookahead", action="store_true")
    args = ap.parse_args()

    s = Settings(nails=int(args.nails), work_side=int(args.work), out_side=int(args.out), steps=int(args.steps), seed=int(args.seed))
    if args.no_lookahead:
        s.lookahead = False

    img = safe_read_image(args.i)

    bbox = face_detect_bbox(img)
    if bbox is None:
        print("[WARN] Face not detected. Center crop.")
        h, w = img.shape[:2]
        cx, cy = w // 2, h // 2
        half = min(h, w) // 2
    else:
        x, y, bw, bh = bbox
        cx = x + bw // 2
        cy = y + bh // 2
        half = int(max(bw, bh) * float(args.crop))

    sq = crop_square(img, cx, cy, half)

    # IMPORTANT: auto-align for generalization
    sq = auto_align_by_eyes(sq)

    # pyramid sides
    pyr = list(s.pyr_sides)
    if pyr[-1] != s.work_side:
        pyr[-1] = s.work_side

    total_steps = s.steps
    steps_levels = []
    remain = total_steps
    for idx, ratio in enumerate(s.pyr_steps_ratio):
        if idx == len(s.pyr_steps_ratio) - 1:
            steps_levels.append(remain)
        else:
            k = int(round(total_steps * float(ratio)))
            steps_levels.append(k); remain -= k

    print(f"[ULTRA] nails={s.nails} total_steps={s.steps} work={s.work_side} out={s.out_side} lookahead={s.lookahead}")
    print(f"[Pyramid] {pyr} steps={steps_levels}")

    opt: Optional[Optim] = None
    last_side = None

    for li, side in enumerate(pyr):
        side = int(side)
        steps_lvl = int(steps_levels[li])

        work_rgb = downsample(sq, side)

        g, W_base, edges, boost = build_dynamic_targets_and_weights(work_rgb, Settings(**{**s.__dict__, "work_side": side}))
        face_m, hair_band = rebuild_face_hair_masks(work_rgb, side)

        # split steps into 3 phases
        r0, r1, r2 = s.phase_ratio
        p0 = int(round(steps_lvl * r0))
        p1 = int(round(steps_lvl * r1))
        p2 = max(0, steps_lvl - p0 - p1)

        # targets
        g_tone = normalize01(gaussian(g, sigma=2.6, preserve_range=True).astype(np.float32))
        g_mid = normalize01(gaussian(g, sigma=1.2, preserve_range=True).astype(np.float32))

        # phase weights
        W0 = phase_weight(W_base, edges, boost, s, 0, face_m, hair_band)
        W1 = phase_weight(W_base, edges, boost, s, 1, face_m, hair_band)
        W2 = phase_weight(W_base, edges, boost, s, 2, face_m, hair_band)

        nails = circle_nails(side, s.nails, margin=2)

        if opt is None:
            opt = Optim(nails, Settings(**{**s.__dict__, "work_side": side}), side)
        else:
            # carry canvas forward
            canvas_resized = resize(opt.canvas, (side, side), anti_aliasing=True).astype(np.float32)
            opt = Optim(nails, Settings(**{**s.__dict__, "work_side": side}), side)
            opt.canvas = np.clip(canvas_resized, 0.0, 1.0).astype(np.float32)
            opt.path = [0]
            opt.tabu = []

        lvl_scale = 1.0 if li == len(pyr) - 1 else 1.30
        a0 = s.alpha_start * lvl_scale
        a1 = s.alpha_end * (1.0 if li == len(pyr) - 1 else 1.15)

        print(f"[Level {li+1}/{len(pyr)}] side={side} steps={steps_lvl} alpha=({a0:.4f}->{a1:.4f})")

        if p0 > 0:
            opt.run(g_tone, W0, p0, a0, max(a1, a0*0.42), f"L{li+1}-TONE")
        if p1 > 0:
            opt.run(g_mid,  W1, p1, max(a1, a0*0.58), max(a1, a0*0.30), f"L{li+1}-EDGE")
        if p2 > 0:
            opt.run(g,      W2, p2, max(a1, a0*0.48), a1, f"L{li+1}-DETAIL")

        last_side = side

    assert opt is not None and last_side is not None

    out_img = np.clip(opt.canvas, 0.0, 1.0)
    out_img = resize(out_img, (s.out_side, s.out_side), anti_aliasing=True).astype(np.float32)
    out8 = (np.clip(out_img, 0.0, 1.0) * 255.0).astype(np.uint8)

    ok = cv2.imwrite(args.o, out8)
    if not ok:
        raise RuntimeError(f"cv2.imwrite failed: {args.o}")
    print(f"[Saved] {args.o}")

    try:
        txt_path = args.o.rsplit(".", 1)[0] + "_order.txt"
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write("-".join(map(str, opt.path)))
        print(f"[Saved] {txt_path}")
    except Exception as e:
        print("[WARN] order save failed:", e)


if __name__ == "__main__":
    main()
