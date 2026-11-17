#!/usr/bin/env python3
"""
String Art Generator (v4)
=========================

A photo -> a single continuous thread wound around N nails on a circular board.

Why this version is different from the legacy v1-v3 scripts:
  * Physically faithful model: every thread has a FIXED darkness determined by the
    real thread width and board size (mm). No per-line "alpha" -- so the preview is
    exactly what you get on the wall.
  * One continuous path from the first to the last thread (the order file is complete
    and buildable). Legacy scripts reset the path at each level/stage.
  * Overlapping threads saturate (1-(1-d)(1-c)) instead of going below black.
  * Auto face crop + importance map derived from the detected face (no hard-coded
    eye/mouth coordinates), optional background fade.
  * Fast: the whole optimisation is vectorised with numpy (seconds, not hours).

Outputs (for `-o out/portrait`):
  out/portrait.png            high-res simulated result (what the board will look like)
  out/portrait_compare.png    target vs result side by side
  out/portrait_order.txt      the nail sequence, step by step, for building
  out/portrait_nails.svg      1:1 scale nail template (print it, tape it on the board)
  out/portrait_stats.json     settings + thread length + line count

Usage:
  python stringart.py -i input/face.jfif -o output/v4/face
  python stringart.py -i photo.jpg -o out/me --nails 300 --diameter 600 --thread 0.15
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass, asdict, field
from typing import List, Optional, Tuple

import numpy as np
import cv2


# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------

@dataclass
class Settings:
    nails: int = 300             # number of nails on the circle
    diameter_mm: float = 600.0   # board (nail circle) diameter
    thread_mm: float = 0.12      # thread width (thin black sewing thread ~0.12, embroidery ~0.25)
    res: int = 700               # optimisation resolution (px across the circle)
    max_lines: int = 6000        # hard cap on the number of threads
    min_skip: int = 12           # don't connect nails closer than this (along the circle)
    max_repeat: int = 1          # how many times the same nail pair may be used
    over_dark: float = 0.5       # penalty for making a pixel darker than the photo (1 = symmetric,
                                 # <1 lets features win over clean skin -> punchier detail)
    refine_passes: int = 0       # local search passes: re-route each nail of the path if it helps
    len_norm: float = 0.0        # 0 = raw error reduction, 1 = per-unit-length (favours short precise lines)
    gamma: float = 0.8           # >1 lighter mid-tones, <1 darker
    contrast: float = 1.0        # CLAHE strength (0 = off)
    edge_weight: float = 1.5     # extra importance on edges/details
    face_weight: float = 2.0     # extra importance inside the detected face
    bg_fade: float = 0.85        # 0 = keep background as is, 1 = fully white background
    zoom: float = 1.6            # crop size relative to detected face width (smaller = tighter)
    render_px: int = 4000        # size of the high-res preview
    start_nail: int = 0
    crop: Optional[Tuple[float, float, float]] = None  # manual crop (cx, cy, size) in px

    # derived (filled in at runtime)
    face_box: Optional[Tuple[int, int, int, int]] = field(default=None)


# ----------------------------------------------------------------------------
# Image I/O (unicode-safe on Windows)
# ----------------------------------------------------------------------------

def read_image(path: str) -> np.ndarray:
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f"Could not read image: {path}")
    return img


def write_image(path: str, img: np.ndarray) -> None:
    ext = os.path.splitext(path)[1] or ".png"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        raise RuntimeError(f"Could not encode {path}")
    buf.tofile(path)


# ----------------------------------------------------------------------------
# Pre-processing: crop -> square target in [0,1] darkness + importance weights
# ----------------------------------------------------------------------------

def detect_face(gray_u8: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    """Largest face (x, y, w, h). Tries OpenCV Haar cascade, then MediaPipe (if the
    installed versions provide them). Returns None if neither is available/finds one."""
    H, W = gray_u8.shape
    try:
        path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
        if os.path.exists(path):
            cascade = cv2.CascadeClassifier(path)
            eq = cv2.equalizeHist(gray_u8)
            min_side = max(24, min(H, W) // 8)
            faces = cascade.detectMultiScale(eq, scaleFactor=1.05, minNeighbors=5,
                                             minSize=(min_side, min_side))
            if len(faces):
                x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
                return int(x), int(y), int(w), int(h)
    except Exception:
        pass
    try:
        import mediapipe as mp  # optional
        if hasattr(mp, "solutions"):
            rgb = cv2.cvtColor(gray_u8, cv2.COLOR_GRAY2RGB)
            with mp.solutions.face_detection.FaceDetection(model_selection=1,
                                                           min_detection_confidence=0.5) as fd:
                res = fd.process(rgb)
            if res.detections:
                b = max(res.detections, key=lambda d: d.score[0]).location_data.relative_bounding_box
                return int(b.xmin * W), int(b.ymin * H), int(b.width * W), int(b.height * H)
    except Exception:
        pass
    return None


def square_crop(gray: np.ndarray, cx: float, cy: float, size: float, out: int) -> np.ndarray:
    """Crop a square centred at (cx,cy) and resample to out x out. Areas outside the
    photo are filled by edge replication (no white bars that would turn into lines)."""
    s = out / size
    M = np.array([[s, 0, out / 2 - s * cx],
                  [0, s, out / 2 - s * cy]], dtype=np.float64)
    interp = cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA
    return cv2.warpAffine(gray, M, (out, out), flags=interp, borderMode=cv2.BORDER_REPLICATE)


def soft_ellipse(n: int, cx: float, cy: float, rx: float, ry: float, soft: float) -> np.ndarray:
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    r = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
    return np.clip((1.0 + soft - r) / soft, 0.0, 1.0).astype(np.float32)


def person_mask(img_bgr: np.ndarray, face: Optional[Tuple[int, int, int, int]]) -> np.ndarray:
    """Soft foreground (person) mask in [0,1] using GrabCut seeded by the face box.
    Works well for portraits on plain/studio backgrounds; returns all-ones if no face."""
    H, W = img_bgr.shape[:2]
    if face is None:
        return np.ones((H, W), np.float32)
    fx, fy, fw, fh = face
    m = np.full((H, W), cv2.GC_PR_BGD, np.uint8)
    x0, x1 = int(max(0, fx - 0.6 * fw)), int(min(W, fx + fw + 0.6 * fw))
    y0 = int(max(0, fy - 0.6 * fh))
    m[y0:, x0:x1] = cv2.GC_PR_FGD
    m[fy:fy + fh, fx + fw // 6: fx + fw - fw // 6] = cv2.GC_FGD
    by, bx = max(2, H // 20), max(2, W // 30)
    m[:by, :] = cv2.GC_BGD
    yl = int(fy + 0.8 * fh)
    m[:yl, :bx] = cv2.GC_BGD
    m[:yl, W - bx:] = cv2.GC_BGD
    try:
        bgd, fgd = np.zeros((1, 65)), np.zeros((1, 65))
        cv2.grabCut(img_bgr, m, None, bgd, fgd, 8, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return np.ones((H, W), np.float32)
    fg = ((m == cv2.GC_FGD) | (m == cv2.GC_PR_FGD)).astype(np.float32)
    k = max(1.0, 0.04 * fw)
    return np.clip(cv2.GaussianBlur(fg, (0, 0), k), 0, 1)


def prepare(img_bgr: np.ndarray, s: Settings):
    gray_u8 = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    H, W = gray_u8.shape
    gray = gray_u8.astype(np.float32) / 255.0

    face = None if s.crop is not None else detect_face(gray_u8)
    if s.face_box is not None:          # user supplied --face
        face = s.face_box
    if s.crop is not None:
        cx, cy, size = s.crop
    elif face is not None:
        fx, fy, fw, fh = face
        cx = fx + fw / 2.0
        cy = fy + fh / 2.0 + 0.04 * fh      # keep the chin inside the circle
        size = fw * s.zoom
    else:
        print("[warn] no face detected - using centre crop (try --face x,y,w,h or --crop cx,cy,size)")
        cx, cy, size = W / 2.0, H / 2.0, float(min(W, H))
    s.face_box = face

    n = s.res
    g = square_crop(gray, cx, cy, size, n)

    # local contrast (CLAHE) blended by strength
    if s.contrast > 0:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        g_eq = clahe.apply(np.clip(g * 255, 0, 255).astype(np.uint8)).astype(np.float32) / 255.0
        g = np.clip(g + s.contrast * 0.6 * (g_eq - g), 0, 1)

    # robust levels on the area inside the circle
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    c = (n - 1) / 2.0
    rr = np.sqrt((xx - c) ** 2 + (yy - c) ** 2) / (n / 2.0)
    inside = rr < 0.98
    lo, hi = np.percentile(g[inside], [0.5, 99.5])
    g = np.clip((g - lo) / max(1e-6, hi - lo), 0, 1)
    g = np.power(g, 1.0 / max(1e-3, s.gamma)) if s.gamma != 1.0 else g
    g = g.astype(np.float32)

    target = 1.0 - g  # darkness 0 (white) .. 1 (black)

    # face / person masks in crop coordinates
    scale = n / size
    if face is not None:
        fx, fy, fw, fh = face
        fcx = (fx + fw / 2.0 - cx) * scale + n / 2.0
        fcy = (fy + fh / 2.0 - cy) * scale + n / 2.0
        face_m = soft_ellipse(n, fcx, fcy, 0.55 * fw * scale, 0.72 * fh * scale, 0.35)
    else:
        face_m = soft_ellipse(n, c, c, 0.30 * n, 0.38 * n, 0.4)
    head_m = square_crop(person_mask(img_bgr, face) if s.bg_fade > 0 else
                         np.ones_like(gray), cx, cy, size, n)
    head_m = np.clip(head_m, 0, 1).astype(np.float32)

    # background fade: push darkness outside the head towards white
    target = target * (1.0 - s.bg_fade * (1.0 - head_m))

    # edge map (structure that must survive)
    blur = cv2.GaussianBlur(g, (0, 0), 1.2)
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    edges = np.sqrt(gx * gx + gy * gy)
    edges = cv2.GaussianBlur(edges, (0, 0), 1.5)
    edges /= max(1e-6, np.percentile(edges[inside], 99))
    edges = np.clip(edges, 0, 1)

    weight = (1.0 + s.face_weight * face_m) * (1.0 + s.edge_weight * edges * (0.4 + 0.6 * head_m))
    circle = np.clip((0.995 - rr) * n / 2.0, 0, 1).astype(np.float32)
    weight = (weight * (0.6 + 0.4 * head_m) * circle).astype(np.float32)
    target = (target * circle).astype(np.float32)
    return target, weight, g, (cx, cy, size), head_m


# ----------------------------------------------------------------------------
# Geometry: nails + anti-aliased thread rasterisation with true thread width
# ----------------------------------------------------------------------------

def nail_positions(n_nails: int, n_px: float) -> np.ndarray:
    """(x, y) of nails in pixel coordinates of an n_px canvas. Nail 0 at the top,
    numbering clockwise (the way you'd count on the real board)."""
    c = (n_px - 1) / 2.0
    r = n_px / 2.0 - 1.0
    k = np.arange(n_nails)
    ang = -np.pi / 2 + 2 * np.pi * k / n_nails
    return np.stack([c + r * np.cos(ang), c + r * np.sin(ang)], axis=1)


def raster_line(p0, p1, n: int, thread_px: float):
    """Xiaolin-Wu style line. Returns flat pixel indices and per-pixel coverage
    (fraction of the pixel area covered by a thread of width thread_px)."""
    x0, y0 = p0
    x1, y1 = p1
    dx, dy = x1 - x0, y1 - y0
    steep = abs(dy) > abs(dx)
    if steep:
        x0, y0, x1, y1, dx, dy = y0, x0, y1, x1, dy, dx
    if x1 < x0:
        x0, x1, y0, y1 = x1, x0, y1, y0
        dx, dy = -dx, -dy
    slope = dy / dx if dx != 0 else 0.0
    xs = np.arange(math.ceil(x0), math.floor(x1) + 1, dtype=np.int32)
    ys = y0 + slope * (xs - x0)
    yi = np.floor(ys).astype(np.int32)
    f = (ys - yi).astype(np.float32)
    sec = math.sqrt(1.0 + slope * slope)
    a = np.concatenate([xs, xs])
    b = np.concatenate([yi, yi + 1])
    w = np.concatenate([1.0 - f, f]) * (thread_px * sec)
    if steep:
        px, py = b, a
    else:
        px, py = a, b
    ok = (px >= 0) & (px < n) & (py >= 0) & (py < n) & (w > 1e-4)
    return (py[ok] * n + px[ok]).astype(np.int32), np.minimum(w[ok], 1.0).astype(np.float32)


class LineBank:
    """For every nail, the concatenated pixels of all lines leaving it. Lets us score
    every possible next thread in one vectorised pass."""

    def __init__(self, nails: np.ndarray, n: int, thread_px: float, min_skip: int):
        self.N = len(nails)
        self.idx: List[np.ndarray] = []
        self.cov: List[np.ndarray] = []
        self.off: List[np.ndarray] = []
        self.js: List[np.ndarray] = []
        cache = {}
        for i in range(self.N):
            parts_i, parts_c, offs, js = [], [], [], []
            pos = 0
            for j in range(self.N):
                d = abs(i - j)
                if min(d, self.N - d) < min_skip:
                    continue
                key = (min(i, j), max(i, j))
                if key not in cache:
                    cache[key] = raster_line(nails[key[0]], nails[key[1]], n, thread_px)
                li, lc = cache[key]
                parts_i.append(li); parts_c.append(lc)
                offs.append(pos); js.append(j)
                pos += len(li)
            self.idx.append(np.concatenate(parts_i))
            self.cov.append(np.concatenate(parts_c))
            self.off.append(np.asarray(offs, dtype=np.int64))
            self.js.append(np.asarray(js, dtype=np.int32))
        self.lens = [np.add.reduceat(c, o).astype(np.float32) + 1e-6 for c, o in zip(self.cov, self.off)]
        self.cache = cache

    def line(self, i: int, j: int):
        return self.cache[(min(i, j), max(i, j))]


# ----------------------------------------------------------------------------
# Optimiser: greedy continuous path with saturating thread model
# ----------------------------------------------------------------------------

def _loss(e: np.ndarray, lam: float) -> np.ndarray:
    """Asymmetric squared error. e = target - current darkness.
    e > 0: board too light (full penalty); e < 0: board too dark (lam * penalty)."""
    if lam == 1.0:
        return e * e
    return np.where(e >= 0, e * e, lam * e * e)


def _gains(bank: "LineBank", nail: int, T, Wt, D, lam: float) -> np.ndarray:
    """Error reduction of adding each line leaving `nail` (vectorised over all lines)."""
    idx, cov, off = bank.idx[nail], bank.cov[nail], bank.off[nail]
    d = D[idx]
    e = T[idx] - d
    delta = (1.0 - d) * cov
    if lam == 1.0:
        g = Wt[idx] * delta * (2.0 * e - delta)
    else:
        g = Wt[idx] * (_loss(e, lam) - _loss(e - delta, lam))
    return np.add.reduceat(g, off)


def _add(D, li, lc):
    D[li] = D[li] + (1.0 - D[li]) * lc


def _remove(D, li, lc):
    D[li] = np.clip(1.0 - (1.0 - D[li]) / np.maximum(1e-6, 1.0 - lc), 0.0, 1.0)


def optimise(target: np.ndarray, weight: np.ndarray, s: Settings, verbose=True):
    n = s.res
    px_mm = s.diameter_mm / n
    thread_px = s.thread_mm / px_mm
    nails = nail_positions(s.nails, n)

    t0 = time.time()
    bank = LineBank(nails, n, thread_px, s.min_skip)
    if verbose:
        print(f"[lines] {len(bank.cache)} nail pairs rasterised in {time.time() - t0:.1f}s "
              f"(thread = {thread_px:.3f} px at {px_mm:.3f} mm/px)")

    T = target.ravel().astype(np.float32)
    Wt = weight.ravel().astype(np.float32)
    D = np.zeros_like(T)               # current darkness of the simulated board
    used = np.zeros((s.nails, s.nails), dtype=np.int16)
    lam = float(s.over_dark)

    def err():
        return float(np.sum(Wt * _loss(T - D, lam)))

    # ---- 1) greedy construction of one continuous path -------------------------
    path = [s.start_nail]
    cur = s.start_nail
    t0 = time.time()
    for step in range(s.max_lines):
        js = bank.js[cur]
        gains = _gains(bank, cur, T, Wt, D, lam)
        gains[used[cur, js] >= s.max_repeat] = -np.inf
        if len(path) >= 2:
            gains[js == path[-2]] = -np.inf
        score = gains / bank.lens[cur] ** s.len_norm if s.len_norm else gains
        k = int(np.argmax(score))
        if not np.isfinite(gains[k]) or gains[k] <= 0:
            if verbose:
                print(f"[greedy] no thread improves the image any more (after {step} threads)")
            break
        j = int(js[k])
        _add(D, *bank.line(cur, j))
        used[cur, j] += 1
        used[j, cur] += 1
        path.append(j)
        cur = j
        if verbose and (step + 1) % 1000 == 0:
            print(f"[greedy] {step + 1:5d} threads  error={err():10.1f}  {time.time() - t0:5.1f}s")
    if verbose:
        print(f"[greedy] {len(path) - 1} threads, error={err():.1f}, {time.time() - t0:.1f}s")

    # ---- 2) local refinement: re-route a -> k -> b through a better nail k' -------
    # (the path stays continuous, so the result is still buildable with one thread)
    pos_of = {}
    for p in range(s.refine_passes):
        t1 = time.time()
        changed = 0
        for m in range(1, len(path) - 1):
            a, k, b = path[m - 1], path[m], path[m + 1]
            la, lb = bank.line(a, k), bank.line(k, b)
            _remove(D, *la); _remove(D, *lb)
            used[a, k] -= 1; used[k, a] -= 1; used[k, b] -= 1; used[b, k] -= 1
            # candidates must be valid from both sides: j in js[a] and in js[b]
            ga = np.full(s.nails, -np.inf, np.float32)
            gb = np.full(s.nails, -np.inf, np.float32)
            ga[bank.js[a]] = _gains(bank, a, T, Wt, D, lam)
            gb[bank.js[b]] = _gains(bank, b, T, Wt, D, lam)
            tot = ga + gb
            tot[used[a] >= s.max_repeat] = -np.inf
            tot[used[b] >= s.max_repeat] = -np.inf
            tot[a] = tot[b] = -np.inf
            k2 = int(np.argmax(tot))
            if not np.isfinite(tot[k2]) or tot[k2] <= tot[k] + 1e-9:
                k2 = k
            if k2 != k:
                changed += 1
            _add(D, *bank.line(a, k2)); _add(D, *bank.line(k2, b))
            used[a, k2] += 1; used[k2, a] += 1; used[k2, b] += 1; used[b, k2] += 1
            path[m] = k2
        if verbose:
            print(f"[refine] pass {p + 1}: re-routed {changed} nails, error={err():.1f}, "
                  f"{time.time() - t1:.1f}s")
        if changed == 0:
            break

    # ---- 3) greedy again from the end (refinement freed some error budget) -------
    if s.refine_passes > 0:
        cur = path[-1]
        added = 0
        while len(path) - 1 < s.max_lines:
            js = bank.js[cur]
            gains = _gains(bank, cur, T, Wt, D, lam)
            gains[used[cur, js] >= s.max_repeat] = -np.inf
            gains[js == path[-2]] = -np.inf
            k = int(np.argmax(gains))
            if not np.isfinite(gains[k]) or gains[k] <= 0:
                break
            j = int(js[k])
            _add(D, *bank.line(cur, j))
            used[cur, j] += 1; used[j, cur] += 1
            path.append(j); cur = j; added += 1
        if verbose and added:
            print(f"[greedy] +{added} threads after refinement, error={err():.1f}")
    return path, D.reshape(n, n)


# ----------------------------------------------------------------------------
# Rendering + exports
# ----------------------------------------------------------------------------

def render(path: List[int], s: Settings, size: int) -> np.ndarray:
    """High-res physically-based render: each thread darkens what's under it
    multiplicatively, by its real coverage."""
    px_mm = s.diameter_mm / size
    thread_px = s.thread_mm / px_mm
    nails = nail_positions(s.nails, size)
    log_t = np.zeros(size * size, dtype=np.float64)
    # draw in chunks to keep memory modest
    buf_i, buf_v = [], []
    for a, b in zip(path[:-1], path[1:]):
        li, lc = raster_line(nails[a], nails[b], size, thread_px)
        buf_i.append(li); buf_v.append(-np.log1p(-np.minimum(lc, 0.999)))
        if len(buf_i) >= 400:
            log_t += np.bincount(np.concatenate(buf_i), weights=np.concatenate(buf_v), minlength=size * size)
            buf_i, buf_v = [], []
    if buf_i:
        log_t += np.bincount(np.concatenate(buf_i), weights=np.concatenate(buf_v), minlength=size * size)
    img = np.exp(-log_t).reshape(size, size)
    # board outline + nails
    out = (img * 255).astype(np.uint8)
    r_dot = max(1, int(round(size / 900)))
    for x, y in nails:
        cv2.circle(out, (int(round(x)), int(round(y))), r_dot, 60, -1, cv2.LINE_AA)
    return out


def write_order(path: List[int], s: Settings, fn: str, length_m: float):
    with open(fn, "w", encoding="utf-8") as f:
        f.write(f"# String art nail order - {s.nails} nails, nail 0 at the top, numbered clockwise\n")
        f.write(f"# {len(path) - 1} threads, ~{length_m:.0f} m of thread "
                f"(board {s.diameter_mm:.0f} mm, thread {s.thread_mm} mm)\n")
        f.write("# Start: tie the thread to the first nail, then go to each next nail in order.\n\n")
        for k in range(0, len(path), 20):
            chunk = path[k:k + 20]
            f.write(f"{k:6d}: " + " ".join(f"{v:3d}" for v in chunk) + "\n")
        f.write("\n# Raw (machine-readable):\n")
        f.write(",".join(map(str, path)) + "\n")


def write_nail_svg(s: Settings, fn: str):
    D = s.diameter_mm
    m = 20.0
    size = D + 2 * m
    c = size / 2
    r = D / 2
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}mm" height="{size}mm" '
             f'viewBox="0 0 {size} {size}">',
             f'<circle cx="{c}" cy="{c}" r="{r}" fill="none" stroke="#aaa" stroke-width="0.2"/>',
             f'<circle cx="{c}" cy="{c}" r="1" fill="#000"/>']
    for k in range(s.nails):
        a = -math.pi / 2 + 2 * math.pi * k / s.nails
        x, y = c + r * math.cos(a), c + r * math.sin(a)
        tx, ty = c + (r + 7) * math.cos(a), c + (r + 7) * math.sin(a)
        parts.append(f'<circle cx="{x:.3f}" cy="{y:.3f}" r="0.8" fill="#000"/>')
        parts.append(f'<text x="{tx:.2f}" y="{ty:.2f}" font-size="3" font-family="Arial" '
                     f'text-anchor="middle" dominant-baseline="middle" '
                     f'transform="rotate({math.degrees(a) + 90:.2f} {tx:.2f} {ty:.2f})">{k}</text>')
    parts.append("</svg>")
    with open(fn, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))


def thread_length_m(path: List[int], s: Settings) -> float:
    ang = -np.pi / 2 + 2 * np.pi * np.asarray(path) / s.nails
    r = s.diameter_mm / 2
    xy = np.stack([r * np.cos(ang), r * np.sin(ang)], 1)
    return float(np.sum(np.linalg.norm(np.diff(xy, axis=0), axis=1)) / 1000.0)


def make_compare(target_gray: np.ndarray, render_bgr: np.ndarray, side: int = 900) -> np.ndarray:
    n = target_gray.shape[0]
    yy, xx = np.mgrid[0:n, 0:n]
    c = (n - 1) / 2
    mask = ((xx - c) ** 2 + (yy - c) ** 2) <= (n / 2) ** 2
    t = np.where(mask, target_gray, 1.0)
    t = cv2.resize((t * 255).astype(np.uint8), (side, side), interpolation=cv2.INTER_AREA)
    t = cv2.cvtColor(t, cv2.COLOR_GRAY2BGR)
    r = cv2.resize(render_bgr, (side, side), interpolation=cv2.INTER_AREA)
    if r.ndim == 2:
        r = cv2.cvtColor(r, cv2.COLOR_GRAY2BGR)
    gap = np.full((side, 20, 3), 255, np.uint8)
    return np.hstack([t, gap, r])


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------

def parse_args(argv=None):
    d = Settings()
    ap = argparse.ArgumentParser(description="Photo -> string art (single continuous thread).")
    ap.add_argument("-i", "--input", required=True, help="input photo")
    ap.add_argument("-o", "--output", default="output/v4/result",
                    help="output path prefix (files get _order.txt, _nails.svg, ...)")
    ap.add_argument("--nails", type=int, default=d.nails)
    ap.add_argument("--diameter", type=float, default=d.diameter_mm, help="board diameter in mm")
    ap.add_argument("--thread", type=float, default=d.thread_mm, help="thread width in mm")
    ap.add_argument("--res", type=int, default=d.res, help="optimisation resolution")
    ap.add_argument("--max-lines", type=int, default=d.max_lines)
    ap.add_argument("--min-skip", type=int, default=d.min_skip)
    ap.add_argument("--max-repeat", type=int, default=d.max_repeat)
    ap.add_argument("--gamma", type=float, default=d.gamma)
    ap.add_argument("--over-dark", type=float, default=d.over_dark,
                    help="penalty for over-darkening (1=symmetric, lower=more detail)")
    ap.add_argument("--refine", type=int, default=d.refine_passes, help="local refinement passes")
    ap.add_argument("--contrast", type=float, default=d.contrast)
    ap.add_argument("--edge-weight", type=float, default=d.edge_weight)
    ap.add_argument("--face-weight", type=float, default=d.face_weight)
    ap.add_argument("--bg-fade", type=float, default=d.bg_fade)
    ap.add_argument("--zoom", type=float, default=d.zoom, help="crop size / face width")
    ap.add_argument("--crop", type=str, default=None, help="manual crop 'cx,cy,size' in photo pixels")
    ap.add_argument("--face", type=str, default=None,
                    help="manual face box 'x,y,w,h' in photo pixels (if auto-detection fails)")
    ap.add_argument("--render", type=int, default=d.render_px, help="preview size in px")
    a = ap.parse_args(argv)
    s = Settings(nails=a.nails, diameter_mm=a.diameter, thread_mm=a.thread, res=a.res,
                 max_lines=a.max_lines, min_skip=a.min_skip, max_repeat=a.max_repeat,
                 gamma=a.gamma, over_dark=a.over_dark, refine_passes=a.refine,
                 contrast=a.contrast, edge_weight=a.edge_weight,
                 face_weight=a.face_weight, bg_fade=a.bg_fade, zoom=a.zoom, render_px=a.render)
    if a.crop:
        s.crop = tuple(float(v) for v in a.crop.split(","))
    if a.face:
        s.face_box = tuple(int(float(v)) for v in a.face.split(","))
    return a, s


def main(argv=None):
    a, s = parse_args(argv)
    out_dir = os.path.dirname(a.output)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    img = read_image(a.input)
    target, weight, gray, crop, _ = prepare(img, s)
    print(f"[input] {img.shape[1]}x{img.shape[0]}  face={s.face_box}  crop={tuple(round(v) for v in crop)}")

    path, _ = optimise(target, weight, s)
    length = thread_length_m(path, s)

    t0 = time.time()
    rendered = render(path, s, s.render_px)
    write_image(a.output + ".png", rendered)
    write_image(a.output + "_compare.png", make_compare(1.0 - target, rendered))
    write_order(path, s, a.output + "_order.txt", length)
    write_nail_svg(s, a.output + "_nails.svg")
    stats = {k: v for k, v in asdict(s).items()}
    stats.update(threads=len(path) - 1, thread_length_m=round(length, 1), input=a.input)
    with open(a.output + "_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print(f"[render] {s.render_px}px in {time.time() - t0:.1f}s")
    print(f"[done] {len(path) - 1} threads, ~{length:.0f} m thread -> {a.output}.png")


if __name__ == "__main__":
    main()
