# string_art_ultra_dynamic_v2.py
# ULTRA-DYNAMIC v2 (quality-first, unlimited steps)
# Fixes:
#  - Robust face detect: MediaPipe -> HaarCascade fallback
#  - One MASTER target at highest res; pyramid levels use downsample (prevents "stuck" / few moves)
#  - Circle mask (removes bottom band / edge fence)
#  - Over-dark adaptive weight penalty (reduces eye starburst)
#  - 3-level pyramid + 3 phases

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

def face_detect_bbox_haar(img_rgb01: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    img_bgr = (img_rgb01[..., ::-1] * 255).astype(np.uint8)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.08, minNeighbors=5, minSize=(60, 60))
    if len(faces) == 0:
        return None

    # choose biggest
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    return (int(x), int(y), int(w), int(h))

def face_detect_bbox(img_rgb01: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    b = face_detect_bbox_mediapipe(img_rgb01)
    if b is not None:
        return b
    return face_detect_bbox_haar(img_rgb01)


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
# Center spoke penalty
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
    out_side: int = 3600
    work_side: int = 900
    steps: int = 65000

    # preprocessing
    clahe_clip: float = 2.4
    clahe_tile: int = 8
    blur_sigma: float = 0.90
    gamma: float = 1.08

    # weights
    w_face: float = 1.00
    w_hair: float = 0.85
    w_bg: float = 0.00012

    w_edge_face: float = 1.20
    w_edge_hair: float = 0.60
    w_land: float = 1.10

    vign_r0: float = 0.88
    vign_pow: float = 4.6

    # movement
    min_step_dist: int = 9
    tabu_len: int = 26

    center_sigma: float = 0.10  # daha dar alan cezalandır
    center_penalty: float = 0.90  # biraz daha güçlü
    center_floor: float = 0.68  # tamamen öldürme, minimum etki kalsın

    # selection
    topk: int = 16
    anneal_prob: float = 0.14

    # alpha schedule (for huge step counts)
    alpha_start: float = 0.085
    alpha_end: float = 0.010

    seed: int = 42


# ============================================================
# Build MASTER target + masks at highest res, then downsample
# ============================================================

def build_master_target_and_masks(work_rgb: np.ndarray, s: Settings):
    side = work_rgb.shape[0]

    g = normalize01(rgb2gray(work_rgb))
    g = apply_clahe_gray01(g, clip_limit=s.clahe_clip, tile=s.clahe_tile)
    g = gaussian(g, sigma=s.blur_sigma, preserve_range=True).astype(np.float32)
    g = normalize01(g)
    g = gamma_correct(g, gamma=s.gamma)
    g = normalize01(g)

    edges = normalize01(sobel(gaussian(g, sigma=1.0, preserve_range=True)))

    # dynamic-ish masks (ellipse based, robust)
    head_el = build_soft_ellipse_mask(side, rx=0.56, ry=0.76, cx=0.50, cy=0.46, softness=0.26)
    face_el = build_soft_ellipse_mask(side, rx=0.44, ry=0.58, cx=0.50, cy=0.50, softness=0.22)

    face_m = face_el
    hair_band = np.clip(head_el - face_m, 0.0, 1.0).astype(np.float32)
    hair_band = hair_band ** 1.6  # <-- kritik: arkaplanı keser, saçı seçer
    hair_band = cv2.GaussianBlur(hair_band, (0, 0), 8).astype(np.float32)
    hair_band = normalize01(hair_band)

    bg = np.clip(1.0 - head_el, 0.0, 1.0).astype(np.float32)

    vign = soft_vignette(side, r0=s.vign_r0, power=s.vign_pow)
    cm = circle_mask(side, r=0.995, blur=3.0)

    # Base weights (aggressive background suppression)
    W_base = (s.w_bg * (bg ** 1.6) + s.w_hair * hair_band + s.w_face * face_m).astype(np.float32)
    W_base *= (0.32 + 0.68 * vign).astype(np.float32)

    # Apply circle mask everywhere
    g *= cm
    edges *= cm
    W_base *= cm
    face_m *= cm
    hair_band *= cm

    # "boost" map: emphasize eyes/mouth zone (ellipse proxy; robust)
    boost = np.zeros((side, side), dtype=np.float32)
    # approximate: center upper face for eyes + mid for mouth
    yy, xx = np.mgrid[0:side, 0:side]
    nx = xx / (side - 1)
    ny = yy / (side - 1)
    eye_zone = np.exp(-(((nx - 0.5) / 0.20) ** 2 + ((ny - 0.36) / 0.14) ** 2)).astype(np.float32)
    mouth_zone = np.exp(-(((nx - 0.5) / 0.24) ** 2 + ((ny - 0.60) / 0.16) ** 2)).astype(np.float32)
    boost = normalize01(0.9 * eye_zone + 0.7 * mouth_zone) * face_m

    return g, edges, W_base, face_m, hair_band, boost


def phase_weight(W_base, edges, boost, s: Settings, phase: int, face_m, hair_band):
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
    return np.clip(W, 1e-6, 10.0).astype(np.float32)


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

    def run(self, target: np.ndarray, W: np.ndarray, steps: int, a0: float, a1: float, label: str,
            boost: Optional[np.ndarray] = None):

        self.W = W.astype(np.float32)
        self.resid = (self.canvas - target.astype(np.float32)).astype(np.float32)

        fails = 0
        for step in range(1, steps + 1):
            cur = self.path[-1]
            alpha_cap = self._alpha_cap(step, steps, a0, a1)

            scored: List[Tuple[float, int, float]] = []
            for j in range(len(self.nails)):
                if j == cur:
                    continue
                imp, a = self._imp_move(cur, j, alpha_cap)
                if imp > 0:
                    scored.append((imp, j, a))

            if not scored:
                fails += 1
                if fails >= 260:
                    break
                if fails % 50 == 0 and len(self.tabu) > 0:
                    self.tabu = self.tabu[len(self.tabu)//2:]
                continue

            fails = 0
            scored.sort(key=lambda x: x[0], reverse=True)

            # anneal: sometimes choose random from topK to avoid rosettes
            j_best, a_best = scored[0][1], scored[0][2]
            if self.rng.random() < self.s.anneal_prob:
                K = min(self.s.topk, len(scored))
                pick = int(self.rng.integers(0, K))
                j_best, a_best = scored[pick][1], scored[pick][2]

            self._apply(cur, j_best, a_best)

            # Over-dark adaptive penalty (targeted: eyes/mouth first)
            if step % 180 == 0:
                over = (self.canvas < (target - 0.08)).astype(np.float32)

                # 1) Boost bölgelerinde daha agresif fren (göz çukuru/yıldız)
                if boost is not None:
                    b = np.clip(boost, 0.0, 1.0).astype(np.float32)
                    eye_over = over * b
                    if np.any(eye_over > 0):
                        eye_over = cv2.GaussianBlur(eye_over, (0, 0), 2).astype(np.float32)
                        self.W *= (1.0 - 0.55 * eye_over).astype(np.float32)

                # 2) Genel hafif fren (tüm yüz)
                if np.any(over > 0):
                    over = cv2.GaussianBlur(over, (0, 0), 2).astype(np.float32)
                    self.W *= (1.0 - 0.22 * over).astype(np.float32)

                self.W = np.clip(self.W, 1e-6, 10.0).astype(np.float32)

            if step % 600 == 0:
                wr = self.W * self.resid
                loss = float(np.sum(wr * wr))
                print(f"[{label}] step={step:6d}/{steps} loss={loss:.2f} cap={alpha_cap:.4f}")

        wr = self.W * self.resid
        loss = float(np.sum(wr * wr))
        print(f"[{label}] done loss={loss:.2f} moves={len(self.path)-1}")


# ============================================================
# Main
# ============================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-i", required=True)
    ap.add_argument("-o", default="output.png")
    ap.add_argument("--nails", type=int, default=240)
    ap.add_argument("--work", type=int, default=900)
    ap.add_argument("--out", type=int, default=3600)
    ap.add_argument("--steps", type=int, default=65000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--crop", type=float, default=1.42)
    args = ap.parse_args()

    s = Settings(nails=int(args.nails), work_side=int(args.work), out_side=int(args.out), steps=int(args.steps), seed=int(args.seed))

    img = safe_read_image(args.i)

    bbox = face_detect_bbox(img)
    if bbox is None:
        print("[WARN] Face not detected (MP+Haar failed). Center crop.")
        h, w = img.shape[:2]
        cx, cy = w // 2, h // 2

        half = min(h, w) // 2
        half = int(half * float(args.crop))

    else:
        x, y, bw, bh = bbox
        cx = x + bw // 2
        cy = y + bh // 2
        half = int(0.5 * max(bw, bh) * float(args.crop))

    sq = crop_square(img, cx, cy, half)

    # MASTER (highest-res) target and masks
    work_rgb_master = downsample(sq, s.work_side)
    gM, eM, WbM, faceM, hairM, boostM = build_master_target_and_masks(work_rgb_master, s)

    # 3-level pyramid (fixed, stable)
    pyr_sides = [420, 720, s.work_side]
    # distribute steps
    steps_total = s.steps
    steps_lv = [int(steps_total * 0.25), int(steps_total * 0.35)]
    steps_lv.append(steps_total - steps_lv[0] - steps_lv[1])

    print(f"[ULTRA v2] nails={s.nails} total_steps={s.steps} work={s.work_side} out={s.out_side}")
    print(f"[Pyramid] {pyr_sides} steps={steps_lv}")

    opt = None

    for li, side in enumerate(pyr_sides):
        side = int(side)
        steps_lvl = int(steps_lv[li])

        # Downsample MASTER targets (IMPORTANT FIX)
        g = downsample(gM, side)
        edges = downsample(eM, side)
        W_base = downsample(WbM, side)
        face_m = downsample(faceM, side)
        hair_band = downsample(hairM, side)
        boost = downsample(boostM, side)

        # phase split
        p0 = int(steps_lvl * 0.40)
        p1 = int(steps_lvl * 0.35)
        p2 = steps_lvl - p0 - p1

        g_tone = normalize01(gaussian(g, sigma=2.6, preserve_range=True).astype(np.float32))
        g_mid  = normalize01(gaussian(g, sigma=1.2, preserve_range=True).astype(np.float32))

        W0 = phase_weight(W_base, edges, boost, s, 0, face_m, hair_band)
        W1 = phase_weight(W_base, edges, boost, s, 1, face_m, hair_band)
        W2 = phase_weight(W_base, edges, boost, s, 2, face_m, hair_band)

        nails = circle_nails(side, s.nails, margin=2)

        if opt is None:
            opt = Optim(nails, s, side)
        else:
            canvas_resized = resize(opt.canvas, (side, side), anti_aliasing=True).astype(np.float32)
            opt = Optim(nails, s, side)
            opt.canvas = np.clip(canvas_resized, 0.0, 1.0).astype(np.float32)
            opt.path = [0]
            opt.tabu = []

        # alpha schedule: a bit stronger at small levels
        lvl_scale = 1.22 if li < len(pyr_sides) - 1 else 1.00
        a0 = s.alpha_start * lvl_scale
        a1 = s.alpha_end

        print(f"[Level {li+1}/{len(pyr_sides)}] side={side} steps={steps_lvl} alpha=({a0:.4f}->{a1:.4f})")

        opt.run(g_tone, W0, p0, a0, max(a1, a0 * 0.50), f"L{li + 1}-TONE", boost=boost)
        opt.run(g_mid, W1, p1, max(a1, a0 * 0.65), max(a1, a0 * 0.35), f"L{li + 1}-EDGE", boost=boost)
        opt.run(g, W2, p2, max(a1, a0 * 0.50), a1, f"L{li + 1}-DETAIL", boost=boost)

    assert opt is not None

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
