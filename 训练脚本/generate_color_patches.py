#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gen_stickers.py —— 批量合成魔方“单个色块”图片，自动按颜色分文件夹 + 命名，直接用于 CNN 颜色分类训练。

每张图 = 一个目标色块（居中）+ 一圈黑色/白色魔方底座 + 部分相邻色块（模拟你实际裁剪时的误差）。
标签就是目标色块的颜色：红色一律放在 red/ 文件夹、文件名以 red_ 开头，并写进 labels.csv，不需要人工拖。

光照条件（比例可调）：
  normal  普通室内光，带轻微明暗渐变
  flash   手机闪光灯：中心过曝热点 + 贴纸高光反光（眩光）+ 高光发白，会让红色发粉、发白
  dark    阴暗角落：欠曝、强噪点、降噪涂抹、偏暖色温、阴影边界
  cast    有色环境光：屏幕蓝光、暖黄台灯、荧光灯偏绿

防“标错”：生成后会检查目标色块里是否还保留足够的颜色信息（比如闪光后的红色至少还有一部分像素是红的、
色相没跑到橙色区间；白色没有被色温染成黄色）。不满足就自动减弱光照效果重画，保证每张图的标签站得住。

依赖：numpy、opencv-python。

示例
  # 6 种颜色，每种 255 个不同色调，每个色调 4 个光照变体 -> 6120 张
  python gen_stickers.py --out stickers --shades 255 --variants 4
  # 只生成大量红色，闪光灯样本占一半
  python gen_stickers.py --out stickers_red --classes red --shades 255 --variants 8 --p-flash 0.5
"""

from __future__ import annotations

import argparse
import colorsys
import csv
import hashlib
import json
import math
import os
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

CLASSES = ["white", "yellow", "red", "orange", "blue", "green"]

# 每种颜色的“基础色”范围（HSV：H 角度 0~360，S、V 0~1，均在 sRGB 空间）。
# 红色色相跨 0°，用负数表示 346°~360°。
RANGES = {
    "red":    dict(h=(-14, 6),   s=(0.70, 1.00), v=(0.55, 0.95)),
    "orange": dict(h=(16, 32),   s=(0.80, 1.00), v=(0.78, 1.00)),
    "yellow": dict(h=(46, 62),   s=(0.70, 1.00), v=(0.85, 1.00)),
    "green":  dict(h=(110, 160), s=(0.65, 1.00), v=(0.50, 0.85)),
    "blue":   dict(h=(200, 232), s=(0.70, 1.00), v=(0.55, 0.95)),
    "white":  dict(h=(0, 360),   s=(0.00, 0.10), v=(0.82, 1.00)),
}
# 光照处理之后，目标色块“看起来”的色相允许落在哪个区间，超出就判为标签不可信、重画
FINAL_HUE = {"red": (-28, 11), "orange": (13, 42), "yellow": (38, 78),
             "green": (75, 180), "blue": (180, 265)}

CONDITIONS = ["normal", "flash", "dark", "cast"]


# --------------------------------------------------------------------------------------
# 颜色工具
# --------------------------------------------------------------------------------------
def srgb_to_lin(c):
    c = np.asarray(c, np.float32)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def lin_to_srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1 / 2.4) - 0.055)


def hsv_srgb(h, s, v):
    return np.array(colorsys.hsv_to_rgb((h % 360) / 360.0, s, v), np.float32)


def halton(i, b):
    f, r = 1.0, 0.0
    while i > 0:
        f /= b
        r += f * (i % b)
        i //= b
    return r


def stable_u(*keys):
    """由任意键得到固定的 [0,1) 随机数，保证可复现。"""
    h = hashlib.md5(":".join(map(str, keys)).encode()).hexdigest()
    return int(h[:8], 16) / 0x100000000


def shade_hsv(cls, shade_id, seed):
    """第 shade_id 个色调：用 Halton 低差异序列把 H/S/V 范围均匀铺满，比纯随机覆盖得更全。"""
    r = RANGES[cls]
    off = [stable_u(seed, cls, k) for k in range(3)]
    u = [(halton(shade_id + 1, b) + o) % 1.0 for b, o in zip((2, 3, 5), off)]
    h = r["h"][0] + u[0] * (r["h"][1] - r["h"][0])
    s = r["s"][0] + u[1] * (r["s"][1] - r["s"][0])
    v = r["v"][0] + u[2] * (r["v"][1] - r["v"][0])
    return h % 360, s, v


def random_hsv(rng, cls):
    r = RANGES[cls]
    return (rng.uniform(*r["h"]) % 360, rng.uniform(*r["s"]), rng.uniform(*r["v"]))


# --------------------------------------------------------------------------------------
# 几何工具
# --------------------------------------------------------------------------------------
def rrect_alpha(X, Y, cx, cy, hx, hy, r):
    """圆角矩形的抗锯齿覆盖率（1 像素过渡）。"""
    r = min(r, hx, hy)
    qx = np.abs(X - cx) - (hx - r)
    qy = np.abs(Y - cy) - (hy - r)
    d = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - r
    return np.clip(0.5 - d, 0, 1).astype(np.float32)


def lowfreq_noise(rng, h, w, cells=4):
    small = rng.normal(0, 1, (cells, cells)).astype(np.float32)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


def gauss_blob(X, Y, cx, cy, ax, ay, ang):
    c, s = math.cos(ang), math.sin(ang)
    dx, dy = X - cx, Y - cy
    u = (c * dx + s * dy) / max(ax, 1e-3)
    v = (-s * dx + c * dy) / max(ay, 1e-3)
    return np.exp(-0.5 * (u * u + v * v)).astype(np.float32)


# --------------------------------------------------------------------------------------
# 单张渲染
# --------------------------------------------------------------------------------------
def render_patch(cls, base_srgb, cond, strength, rng, S, cfg):
    """返回 (uint8 RGB 图像 S×S, 目标色块掩膜 S×S, 参数说明 dict)"""
    C = int(1.6 * S)                      # 渲染分辨率：每个魔方格子 C 像素
    N = 3 * C                             # 画布 = 3×3 个格子，目标在正中间
    ys, xs = np.mgrid[0:N, 0:N].astype(np.float32) + 0.5
    info = {}

    # ---- 魔方外观 ----
    style = rng.choice(["black", "stickerless", "white"], p=[0.6, 0.3, 0.1])
    if style == "black":
        body = srgb_to_lin(np.full(3, rng.uniform(0.04, 0.16)))
        gap, rad = rng.uniform(0.05, 0.11), rng.uniform(0.05, 0.35)
        gloss_st = rng.uniform(0.5, 1.0)
    elif style == "stickerless":
        body = srgb_to_lin(np.full(3, rng.uniform(0.08, 0.28)))
        gap, rad = rng.uniform(0.012, 0.035), rng.uniform(0.02, 0.18)
        gloss_st = rng.uniform(0.15, 0.55)
    else:
        body = srgb_to_lin(np.full(3, rng.uniform(0.82, 0.95)))
        gap, rad = rng.uniform(0.05, 0.10), rng.uniform(0.05, 0.30)
        gloss_st = rng.uniform(0.5, 1.0)
    info["style"] = str(style)

    # 背景（魔方边缘以外，比如桌面、手）
    if rng.random() < 0.3:
        bg = srgb_to_lin(hsv_srgb(rng.uniform(15, 35), rng.uniform(0.25, 0.55), rng.uniform(0.45, 0.9)))
    else:
        bg = srgb_to_lin(hsv_srgb(rng.uniform(0, 360), rng.uniform(0, 0.35), rng.uniform(0.15, 0.95)))
    albedo = np.empty((N, N, 3), np.float32)
    albedo[:] = bg
    albedo *= (1 + 0.08 * lowfreq_noise(rng, N, N, 6))[..., None]

    # 魔方可能在某一侧结束（目标色块位于边或角）
    edges = {k: rng.random() < cfg["p_edge"] for k in ("l", "r", "t", "b")}
    lip = rng.uniform(0.02, 0.08) * C
    big = 10 * C
    x0 = C - lip if edges["l"] else -big
    x1 = 2 * C + lip if edges["r"] else N + big
    y0 = C - lip if edges["t"] else -big
    y1 = 2 * C + lip if edges["b"] else N + big
    body_a = rrect_alpha(xs, ys, (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2, (y1 - y0) / 2,
                         rng.uniform(0.05, 0.3) * C)
    albedo = albedo * (1 - body_a[..., None]) + body * body_a[..., None]
    gloss = 0.1 * (1 - body_a) + rng.uniform(0.2, 0.6) * body_a

    # 9 个色块：中间是目标，周围随机颜色
    target_a = None
    for j in (-1, 0, 1):
        for i in (-1, 0, 1):
            if (i == -1 and edges["l"]) or (i == 1 and edges["r"]) or (j == -1 and edges["t"]) or (j == 1 and edges["b"]):
                continue
            cx, cy = (i + 1.5) * C, (j + 1.5) * C
            hs = (0.5 - gap) * C
            a = rrect_alpha(xs, ys, cx, cy, hs, hs, rad * hs)
            if i == 0 and j == 0:
                col = base_srgb * (1 + rng.normal(0, 0.015, 3))
                target_a = a
            else:
                ncls = CLASSES[rng.integers(len(CLASSES))]
                col = hsv_srgb(*random_hsv(rng, ncls))
            alb = srgb_to_lin(np.clip(col, 0, 1))
            tex = (1 + 0.04 * lowfreq_noise(rng, N, N, 5))[..., None] * alb
            if i == 0 and j == 0:
                if cls == "white" and rng.random() < 0.15:     # 白色中心块常有品牌 logo
                    lr = rng.uniform(0.15, 0.35) * hs
                    logo = rrect_alpha(xs, ys, cx, cy, lr, lr, rng.uniform(0.2, 1.0) * lr)
                    lcol = srgb_to_lin(hsv_srgb(rng.uniform(0, 360), rng.uniform(0, 0.25), rng.uniform(0.15, 0.6)))
                    tex = tex * (1 - logo[..., None]) + lcol * logo[..., None]
                if rng.random() < 0.1:                         # 划痕 / 磨损
                    scr = np.zeros((N, N), np.float32)
                    for _ in range(rng.integers(1, 5)):
                        p = rng.uniform(C, 2 * C, 4).astype(int)
                        cv2.line(scr, (p[0], p[1]), (p[2], p[3]), 1.0, 1, cv2.LINE_AA)
                    tex = tex + scr[..., None] * 0.15
            albedo = albedo * (1 - a[..., None]) + tex * a[..., None]
            gloss = gloss * (1 - a) + gloss_st * a

    # ---- 光照（线性空间）----
    k = strength
    t = (xs * math.cos(th := rng.uniform(0, 2 * math.pi)) + ys * math.sin(th)) / N * 2 - 1
    t = t - t.mean()
    if cond == "flash":
        B, grad = rng.uniform(0.5, 1.0), rng.uniform(0, 0.15)
    elif cond == "dark":
        B = (1 - k) * 0.6 + k * rng.uniform(0.04, 0.3)
        grad = rng.uniform(0.2, 0.8) * k
    elif cond == "cast":
        B, grad = rng.uniform(0.45, 1.05), rng.uniform(0, 0.4)
    else:
        B, grad = rng.uniform(0.55, 1.15), rng.uniform(0, 0.35)
    E = B * np.clip(1 + grad * t, 0.05, None)

    if cond == "dark" and rng.random() < 0.5:                   # 硬一点的阴影边界
        a_, b_ = rng.normal(0, 1, 2)
        d = (xs - N / 2) * a_ + (ys - N / 2) * b_
        d = d / (np.hypot(a_, b_) + 1e-6) - rng.uniform(-0.5, 0.5) * C
        soft = rng.uniform(0.05, 0.4) * C
        E = E * (1 - k * rng.uniform(0.4, 0.8) * (1 / (1 + np.exp(-d / soft))))

    G = np.zeros((N, N), np.float32)
    if cond == "flash":
        hx, hy = 1.5 * C + rng.normal(0, 0.45) * C, 1.5 * C + rng.normal(0, 0.45) * C
        E = E + k * rng.uniform(0.8, 3.5) * gauss_blob(xs, ys, hx, hy, *(2 * [rng.uniform(0.5, 2.0) * C]), 0)
        for _ in range(1 if rng.random() < 0.7 else 2):        # 镜面眩光斑
            ax = rng.uniform(0.12, 0.55) * C
            G += k * rng.uniform(1.0, 6.0) * gauss_blob(
                xs, ys, hx + rng.normal(0, 0.3) * C, hy + rng.normal(0, 0.3) * C,
                ax, ax * rng.uniform(0.3, 1.0), rng.uniform(0, math.pi))
        if rng.random() < 0.25:                                 # 条状反光
            G += k * rng.uniform(0.8, 3.0) * gauss_blob(
                xs, ys, hx, hy, rng.uniform(0.6, 1.5) * C, rng.uniform(0.03, 0.08) * C, rng.uniform(0, math.pi))
        info["flash_peak"] = float(G.max())
    elif rng.random() < (0.4 if cond == "normal" else 0.15):    # 普通环境下的弱反光
        ax = rng.uniform(0.3, 1.0) * C
        G += rng.uniform(0.1, 0.6) * gauss_blob(xs, ys, rng.uniform(C, 2 * C), rng.uniform(C, 2 * C),
                                                ax, ax * rng.uniform(0.4, 1.0), rng.uniform(0, math.pi))
    if rng.random() < 0.3:                                      # 暗角
        r2 = ((xs - N / 2) ** 2 + (ys - N / 2) ** 2) / (N / 2) ** 2
        E = E * (1 - rng.uniform(0.1, 0.4) * r2)

    # 光源颜色 / 白平衡残差
    if cond == "cast":
        gains = 1 + k * rng.normal(0, 0.16, 3)
    else:
        if cond == "dark":
            temp = rng.uniform(0, 0.8) * k if rng.random() < 0.6 else rng.normal(0, 0.25)
        elif cond == "flash":
            temp = rng.normal(-0.05, 0.12)
        else:
            temp = rng.normal(0, 0.22)
        gains = np.array([1 + 0.16 * temp, 1.0, 1 - 0.2 * temp])
    gains = np.clip(gains, 0.6, 1.5).astype(np.float32)
    gains /= gains.mean()

    L = albedo * E[..., None] * gains + (G * gloss)[..., None] * gains
    L *= rng.uniform(0.6, 1.0) if cond == "flash" else 1.0     # 自动曝光会压一点

    # 手机式高光处理：过曝越多越往白色推（红色闪光后发粉发白就是这么来的）
    over = np.clip(L.max(axis=-1, keepdims=True) - 1, 0, None)
    w = 1 - np.exp(-over * rng.uniform(0.6, 2.0))
    L = np.clip(L, 0, 1)
    L = L + (1 - L) * w
    img = lin_to_srgb(L).astype(np.float32)

    # ---- 裁剪 + 透视（模拟你从照片里切色块时的偏差）----
    m = rng.uniform(cfg["margin_min"], cfg["margin_max"])
    hs = (0.5 + m) * C
    cx, cy = 1.5 * C + rng.uniform(-0.08, 0.08) * C, 1.5 * C + rng.uniform(-0.08, 0.08) * C
    ang = math.radians(rng.uniform(-30, 30) if rng.random() < 0.8 else rng.uniform(0, 90))
    ca, sa = math.cos(ang), math.sin(ang)
    quad = np.array([[-hs, -hs], [hs, -hs], [hs, hs], [-hs, hs]], np.float32)
    quad = quad @ np.array([[ca, sa], [-sa, ca]], np.float32) + [cx, cy]
    quad += rng.normal(0, rng.uniform(0, 0.06) * C, (4, 2)).astype(np.float32)
    S2 = 2 * S
    M = cv2.getPerspectiveTransform(quad.astype(np.float32),
                                    np.float32([[0, 0], [S2, 0], [S2, S2], [0, S2]]))
    out = cv2.warpPerspective(img, M, (S2, S2), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    msk = cv2.warpPerspective(target_a, M, (S2, S2), flags=cv2.INTER_LINEAR)
    out = cv2.resize(out, (S, S), interpolation=cv2.INTER_AREA)
    msk = cv2.resize(msk, (S, S), interpolation=cv2.INTER_AREA)

    # ---- 相机：模糊、噪声、降噪、压缩 ----
    if rng.random() < 0.35:
        out = cv2.GaussianBlur(out, (0, 0), rng.uniform(0.3, 1.3))
    if rng.random() < 0.1:
        L_ = int(rng.integers(3, 8))
        ker = np.zeros((L_, L_), np.float32)
        ker[L_ // 2] = 1
        R_ = cv2.getRotationMatrix2D((L_ / 2 - 0.5, L_ / 2 - 0.5), rng.uniform(0, 180), 1)
        ker = cv2.warpAffine(ker, R_, (L_, L_))
        out = cv2.filter2D(out, -1, ker / max(ker.sum(), 1e-6))
    if cond == "dark":
        sig = rng.uniform(0.02, 0.07) * (0.4 + 0.6 * k)
        out = out + rng.normal(0, sig, out.shape).astype(np.float32)
        out = out + rng.normal(0, sig * 0.6, (S, S, 1)).astype(np.float32)
        if rng.random() < 0.6:                                  # 手机降噪的涂抹感
            out = cv2.GaussianBlur(np.clip(out, 0, 1), (0, 0), rng.uniform(0.4, 1.0))
    else:
        out = out + rng.normal(0, rng.uniform(0.003, 0.015), out.shape).astype(np.float32)
    out8 = (np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8)
    if rng.random() < 0.8:
        q = int(rng.integers(40, 96))
        ok, enc = cv2.imencode(".jpg", cv2.cvtColor(out8, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])
        out8 = cv2.cvtColor(cv2.imdecode(enc, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    info.update(margin=round(float(m), 3), gains=[round(float(g), 3) for g in gains])
    return out8, msk, info


def check_label(cls, img8, msk, cfg):
    """检查目标色块是否仍然“看得出是这个颜色”。返回 (是否通过, 指标)。
    白色要求饱和度中位数 <= 0.28；彩色要求至少 min_color_frac 的像素饱和度 >= 0.35。
    两者之间留了空档，避免生成“像白又像橙”的样本把白色和彩色的边界教糊。"""
    hsv = cv2.cvtColor(img8.astype(np.float32) / 255, cv2.COLOR_RGB2HSV)
    m = msk > 0.6
    if m.sum() < 10:
        return False, {"reason": "mask_too_small"}
    H, Sat, V = hsv[..., 0][m], hsv[..., 1][m], hsv[..., 2][m]
    if cls == "white":
        ok = np.median(Sat) <= cfg["white_max_sat"] and np.median(V) >= 0.15
        return ok, {"med_s": float(np.median(Sat)), "med_v": float(np.median(V))}
    colored = (Sat >= cfg["sat_thr"]) & (V >= 0.09)
    frac = float(colored.mean())
    if frac < cfg["min_color_frac"]:
        return False, {"color_frac": frac}
    ang = np.radians(H[colored])
    hue = math.degrees(math.atan2(np.sin(ang).mean(), np.cos(ang).mean()))   # 圆周平均，-180~180
    lo, hi = FINAL_HUE[cls]
    if lo < 0:
        ok = lo <= hue <= hi
    else:
        hue = hue % 360
        ok = lo <= hue <= hi
    return ok, {"color_frac": round(frac, 3), "hue": round(hue, 1)}


# --------------------------------------------------------------------------------------
# 批量
# --------------------------------------------------------------------------------------
def pick_condition(rng, cfg):
    p = np.array([1 - cfg["p_flash"] - cfg["p_dark"] - cfg["p_cast"], cfg["p_flash"], cfg["p_dark"], cfg["p_cast"]])
    p = np.clip(p, 0, None)
    return CONDITIONS[int(rng.choice(4, p=p / p.sum()))]


def work(job):
    cls, shade_id, var_id, cfg = job
    rng = np.random.default_rng([cfg["seed"], CLASSES.index(cls), shade_id, var_id])
    h, s, v = shade_hsv(cls, shade_id, cfg["seed"])
    base = hsv_srgb(h, s, v)
    split = "val" if stable_u(cfg["seed"], "split", cls, shade_id) < cfg["val_frac"] else "train"
    cond = pick_condition(rng, cfg)
    tries, metr = 0, {}
    for strength in (1.0, 0.75, 0.55, 0.4, 0.25, 0.1):
        img, msk, info = render_patch(cls, base, cond, strength, rng, cfg["size"], cfg)
        ok, metr = check_label(cls, img, msk, cfg)
        tries += 1
        if ok:
            break
    else:   # 实在不行就退回普通光照
        cond, strength = "normal", 0.0
        for _ in range(10):
            img, msk, info = render_patch(cls, base, "normal", 1.0, rng, cfg["size"], cfg)
            ok, metr = check_label(cls, img, msk, cfg)
            if ok:
                break
    name = f"{cls}_{shade_id:04d}_{var_id:02d}_{cond}.{cfg['ext']}"
    rel = Path(split) / cls / name
    dst = Path(cfg["out"]) / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    params = [cv2.IMWRITE_JPEG_QUALITY, 95] if cfg["ext"] == "jpg" else []
    cv2.imwrite(str(dst), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), params)
    hexrgb = "#" + "".join(f"{int(round(c * 255)):02x}" for c in base)
    return dict(file=rel.as_posix(), label=cls, split=split, shade_id=shade_id, variant=var_id,
                base_h=round(h, 1), base_s=round(s, 3), base_v=round(v, 3), base_rgb=hexrgb,
                condition=cond, strength=strength, tries=tries, ok=bool(ok), **{k: v_ for k, v_ in metr.items() if k != "reason"})


def _spread(lst, k):
    """从列表里均匀挑 k 个（覆盖不同色调），不是只取前 k 个。"""
    if len(lst) <= k:
        return lst
    return [lst[int(i * len(lst) / k)] for i in range(k)]


def make_preview(out, rows, classes, size, per_row=12):
    cell = max(size, 64) * 3 // 2
    pad, lab_w = 4, 110
    if len(classes) == 1:        # 只生成一种颜色时：每种光照一行
        cls = classes[0]
        lines = [(f"{cls}/{cond}", _spread([x for x in rows if x["condition"] == cond], per_row)) for cond in CONDITIONS]
    else:                        # 多种颜色：每种颜色一行，各光照条件各挑几张
        lines = []
        for cls in classes:
            picks = []
            for cond in CONDITIONS:
                picks += _spread([x for x in rows if x["label"] == cls and x["condition"] == cond], per_row // 4)
            lines.append((cls, picks[:per_row]))
    grid = np.full((len(lines) * (cell + pad) + pad, lab_w + per_row * (cell + pad) + pad, 3), 255, np.uint8)
    for r, (text, picks) in enumerate(lines):
        y = pad + r * (cell + pad)
        cv2.putText(grid, text, (6, y + cell // 2 + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
        for c, x in enumerate(picks):
            im = cv2.imread(str(Path(out) / x["file"]))
            im = cv2.resize(im, (cell, cell), interpolation=cv2.INTER_NEAREST)
            xx = lab_w + pad + c * (cell + pad)
            grid[y:y + cell, xx:xx + cell] = im
            cv2.putText(grid, x["condition"], (xx + 3, y + cell - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                        (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(grid, x["condition"], (xx + 3, y + cell - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                        (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(str(Path(out) / "preview.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 92])


def main():
    p = argparse.ArgumentParser(description="批量合成魔方单色块图片（自动标注），用于 CNN 颜色分类")
    p.add_argument("--out", default="stickers")
    p.add_argument("--classes", default=",".join(CLASSES), help="要生成的颜色，逗号分隔，如 red 或 red,orange")
    p.add_argument("--shades", type=int, default=255, help="每种颜色多少个不同的基础色调")
    p.add_argument("--variants", type=int, default=4, help="每个色调生成多少张不同光照/角度的图")
    p.add_argument("--size", type=int, default=64, help="输出图片边长（像素）")
    p.add_argument("--p-flash", type=float, default=0.30, help="闪光灯/眩光样本比例")
    p.add_argument("--p-dark", type=float, default=0.20, help="阴暗角落样本比例")
    p.add_argument("--p-cast", type=float, default=0.10, help="有色环境光样本比例（其余为普通光）")
    p.add_argument("--p-edge", type=float, default=0.12, help="目标色块在魔方边缘（旁边露出背景）的概率，按每条边算")
    p.add_argument("--margin-min", type=float, default=-0.05, help="裁剪框比色块大多少（相对格子边长），负数表示切进色块里")
    p.add_argument("--margin-max", type=float, default=0.30)
    p.add_argument("--min-color-frac", type=float, default=0.30,
                   help="彩色色块至少要有多少比例的像素保留明显颜色，否则视为标签不可信并减弱光照重画")
    p.add_argument("--val-frac", type=float, default=0.1, help="验证集比例（按色调划分，同一色调不会同时出现在训练和验证）")
    p.add_argument("--format", choices=["jpg", "png"], default="jpg")
    p.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    classes = [c.strip().lower() for c in a.classes.split(",") if c.strip()]
    for c in classes:
        if c not in CLASSES:
            raise SystemExit(f"未知颜色 {c}，可选：{CLASSES}")
    if a.p_flash + a.p_dark + a.p_cast > 1:
        raise SystemExit("--p-flash + --p-dark + --p-cast 不能超过 1")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = dict(out=str(out), size=a.size, p_flash=a.p_flash, p_dark=a.p_dark, p_cast=a.p_cast, p_edge=a.p_edge,
               margin_min=a.margin_min, margin_max=a.margin_max, min_color_frac=a.min_color_frac,
               val_frac=a.val_frac, ext=a.format, seed=a.seed,
               sat_thr=0.35, white_max_sat=0.28)
    jobs = [(c, s, v, cfg) for c in classes for s in range(a.shades) for v in range(a.variants)]
    print(f"生成 {len(jobs)} 张：{len(classes)} 种颜色 × {a.shades} 色调 × {a.variants} 变体 -> {out.resolve()}")

    rows = []
    with Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap(work, jobs, chunksize=16), 1):
            rows.append(r)
            if i % 500 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)}")

    keys = ["file", "label", "class_id", "split", "shade_id", "variant", "base_h", "base_s", "base_v", "base_rgb",
            "condition", "strength", "tries", "ok", "color_frac", "hue", "med_s", "med_v"]
    names_sorted = sorted(classes)   # 与 torchvision ImageFolder / Keras 的类别编号一致（按字母排序）
    for r in rows:
        r["class_id"] = names_sorted.index(r["label"])
    with open(out / "labels.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    (out / "classes.txt").write_text("\n".join(names_sorted) + "\n", encoding="utf-8")

    stats = {}
    for r in rows:
        s = stats.setdefault(r["label"], {"train": 0, "val": 0, **{c: 0 for c in CONDITIONS}, "weakened": 0})
        s[r["split"]] += 1
        s[r["condition"]] += 1
        s["weakened"] += r["tries"] > 1
    (out / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    make_preview(out, rows, classes, a.size)
    print("\n颜色      train   val  normal flash  dark  cast  减弱过光照")
    for c in classes:
        s = stats[c]
        print(f"{c:<8} {s['train']:>6} {s['val']:>5} {s['normal']:>7} {s['flash']:>5} {s['dark']:>5} {s['cast']:>5} {s['weakened']:>9}")
    print(f"\n完成。目录结构 {out}/train/<颜色>/*.{a.format}、{out}/val/<颜色>/...，"
          f"另有 labels.csv、classes.txt、preview.jpg")


if __name__ == "__main__":
    main()
