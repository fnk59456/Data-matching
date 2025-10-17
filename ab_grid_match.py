# ab_grid_match.py
# -*- coding: utf-8 -*-
"""
Row/Col 格點對齊工具 (A vs B)
================================
這支程式讀取 A 面 / B 面的格點 CSV，嘗試旋轉 / 翻轉 / 整數平移，找到最佳對齊方式。
最後輸出：
  - AB_grid_mapping.csv  → A/B 的一對一對應表
  - raw_overlay.png      → 原始 ROI_X/ROI_Y 疊圖
  - aligned_overlay.png  → 格點對齊後的疊圖
  - AB_grid_stats.json   → 匯總統計與所選的參數

執行方式：
  py ab_grid_match.py
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree as KDTree

# ============================================================
# 【可調整參數】路徑 & 檔名 (修改這裡就好)
# ============================================================

# A 面 (翻前) CSV
A_CSV = "data/PAD.csv"

# B 面 (翻後) CSV
B_CSV = "data/PIG.csv"

# 輸出資料夾
OUTDIR = "out"

# 是否繪圖時反轉 Y 軸 (如果影像座標是向下遞增 → True)
INVERT_Y = True

# 嘗試的旋轉角度 (deg)
ROT_CANDIDATES = (0, 90, 180, 270)

# 嘗試的翻轉模式
# "none"=無翻轉, "h"=水平翻轉, "v"=垂直翻轉, "hv"=水平+垂直
FLIP_MODES = ("none", "h", "v", "hv")

# ============================================================
# 工具函式
# ============================================================

def axis_equal_invert(ax, invert_y=False):
    ax.set_aspect('equal', adjustable='box')
    if invert_y:
        ax.invert_yaxis()

def ensure_cols(df: pd.DataFrame, name: str):
    need = {"ROI_X", "ROI_Y", "Row", "Col"}
    miss = list(need - set(df.columns))
    if miss:
        raise ValueError(f"[{name}] 缺少欄位：{miss}")

def transform_grid(rc: np.ndarray, rot_deg: int, flip: str):
    rc = rc.copy().astype(float)
    if flip in ("v", "hv"):
        rc[:, 0] = -rc[:, 0]
    if flip in ("h", "hv"):
        rc[:, 1] = -rc[:, 1]
    th = np.deg2rad(rot_deg % 360)
    c, s = np.cos(th), np.sin(th)
    R = np.array([[c, -s], [s, c]])
    return rc @ R.T

def nearest_integer_shift(b_rcf: np.ndarray, a_rc: np.ndarray, nn_radius=2.0):
    tree = KDTree(a_rc)
    d, idx = tree.query(b_rcf, k=1)
    use = d.ravel() <= nn_radius
    if use.sum() == 0:
        dr = int(round(np.min(a_rc[:,0]) - np.min(b_rcf[:,0])))
        dc = int(round(np.min(a_rc[:,1]) - np.min(b_rcf[:,1])))
        return dr, dc, 0
    diffs = a_rc[idx[use].ravel()] - b_rcf[use]
    dr = int(round(np.median(diffs[:,0])))
    dc = int(round(np.median(diffs[:,1])))
    return dr, dc, int(use.sum())

def score_alignment(b_rcf: np.ndarray, a_set: set, dr: int, dc: int):
    b_shift = np.round(b_rcf + np.array([dr, dc])).astype(int)
    hits = sum((r,c) in a_set for r,c in b_shift)
    return hits, len(b_shift) - hits

def choose_best_transform(a_rc, b_rc):
    a_set = set(map(tuple, a_rc))
    best = None
    for rot in ROT_CANDIDATES:
        for flip in FLIP_MODES:
            b_rcf = transform_grid(b_rc, rot, flip)
            dr, dc, used = nearest_integer_shift(b_rcf, a_rc, nn_radius=2.0)
            hits, miss = score_alignment(b_rcf, a_set, dr, dc)
            if (best is None) or (hits > best["hits"]):
                best = dict(rot=rot, flip=flip, dr=dr, dc=dc,
                            hits=hits, used=used, miss=miss)
    return best

def plot_overlay(a_xy, b_xy, out_png, title, invert_y=False):
    fig, ax = plt.subplots(figsize=(9,6.5))
    ax.scatter(a_xy[:,0], a_xy[:,1], s=10, c="blue", alpha=0.6, label="A")
    ax.scatter(b_xy[:,0], b_xy[:,1], s=10, c="red", alpha=0.6, label="B")
    ax.legend()
    ax.set_title(title)
    ax.set_xlabel("X"); ax.set_ylabel("Y")
    axis_equal_invert(ax, invert_y)
    fig.tight_layout()
    fig.savefig(out_png, dpi=140)
    plt.close(fig)

def fit_grid_to_xy_affine(a_rc: np.ndarray, a_xy: np.ndarray):
    """
    以 A 面資料擬合仿射模型：
        [X Y] ≈ [Row Col 1] @ W ，W 為 3x2 矩陣
    回傳 W (3x2)
    """
    R = a_rc.astype(float)
    N = R.shape[0]
    M = np.column_stack([R, np.ones(N)])     # (N,3)
    # 最小平方法解 W，使 M @ W ≈ a_xy
    W, *_ = np.linalg.lstsq(M, a_xy, rcond=None)
    return W  # (3,2)

def grid_to_xy(rc: np.ndarray, W: np.ndarray):
    """
    使用擬合好的 W 將 (Row,Col) 轉為 (X,Y)
    rc: (N,2), W: (3,2)
    """
    R = rc.astype(float)
    M = np.column_stack([R, np.ones(len(R))])  # (N,3)
    return M @ W  # (N,2)

def plot_overlay_three_from_grid(a_rc, b_rc_raw, b_rc_aligned, W, out_png, title, invert_y=False):
    """
    以格點(Row,Col)透過 W 推回到 (X,Y) 的三色疊圖：
      A=橘、B原始=藍、B對齊=紫
    """
    a_xy_vis = grid_to_xy(a_rc, W)
    b_xy_raw_vis = grid_to_xy(b_rc_raw, W)
    b_xy_aligned_vis = grid_to_xy(b_rc_aligned, W)

    fig, ax = plt.subplots(figsize=(10.5,7))
    ax.scatter(a_xy_vis[:,0],           a_xy_vis[:,1],           s=14, c="#f39c12", alpha=0.70, label="A (格點)")
    ax.scatter(b_xy_raw_vis[:,0],       b_xy_raw_vis[:,1],       s=10, c="#3498db", alpha=0.55, label="B (格點-原始)")
    ax.scatter(b_xy_aligned_vis[:,0],   b_xy_aligned_vis[:,1],   s=18, c="#8e44ad", alpha=0.75, label="B (格點-對齊)")

    ax.legend(frameon=True)
    ax.set_title(title)
    ax.set_xlabel("X"); ax.set_ylabel("Y")
    axis_equal_invert(ax, invert_y)
    fig.tight_layout()
    fig.savefig(out_png, dpi=140)
    plt.close(fig)

# ============================================================
# 主流程
# ============================================================

def auto_match():
    os.makedirs(OUTDIR, exist_ok=True)

    # 讀 CSV
    A = pd.read_csv(A_CSV); B = pd.read_csv(B_CSV)
    ensure_cols(A, "A"); ensure_cols(B, "B")

    # 取格點與座標
    a_rc = A[["Row","Col"]].to_numpy(int)
    b_rc = B[["Row","Col"]].to_numpy(int)
    a_xy = A[["ROI_X","ROI_Y"]].to_numpy(float)
    b_xy = B[["ROI_X","ROI_Y"]].to_numpy(float)

    # 參考：原始 ROI 疊圖（未格點化）
    raw_overlay_png = os.path.join(OUTDIR,"raw_overlay.png")
    plot_overlay(a_xy, b_xy, raw_overlay_png, "原始疊圖 (A vs B)", invert_y=INVERT_Y)

    # 在格點空間找最佳組合（旋轉/翻轉/整數平移）
    best = choose_best_transform(a_rc, b_rc)
    rot, flip, dr, dc, hits = best["rot"], best["flip"], best["dr"], best["dc"], best["hits"]
    print(f"[最佳組合] rot={rot}°, flip={flip}, shift=({dr},{dc}), hits={hits}")

    # 對齊後的 B 格點
    b_rcf = transform_grid(b_rc, rot, flip)
    b_rc_aligned = np.round(b_rcf + np.array([dr, dc])).astype(int)

    # 擬合 A 的 (Row,Col)->(X,Y) 仿射模型（用於把格點投回座標畫圖）
    W = fit_grid_to_xy_affine(a_rc, a_xy)

    # 三色格點疊圖（A=橘、B原=藍、B對齊=紫）
    aligned_overlay_png = os.path.join(OUTDIR, "aligned_overlay.png")
    plot_overlay_three_from_grid(
        a_rc=a_rc,
        b_rc_raw=b_rc,
        b_rc_aligned=b_rc_aligned,
        W=W,
        out_png=aligned_overlay_png,
        title="格點疊圖 (A=橘, B原=藍, B對齊=紫)",
        invert_y=INVERT_Y,
    )

    # 生成 B→A 的 1-to-1 對應（命中才有 A_ROI_X/Y）
    a_map = {(int(r), int(c)): i for i, (r, c) in enumerate(a_rc)}
    a_x = np.full(len(B), np.nan); a_y = np.full(len(B), np.nan)
    match_index = []
    for i, (r, c) in enumerate(b_rc_aligned):
        j = a_map.get((int(r), int(c)), -1)
        match_index.append(j)
        if j >= 0:
            a_x[i], a_y[i] = a_xy[j]

    # 命中點的二色疊圖（A=橘、B對齊=紫，只畫命中）
    hit_mask = np.isfinite(a_x)
    b_xy_aligned = np.column_stack([a_x[hit_mask], a_y[hit_mask]])
    aligned_hits_png = os.path.join(OUTDIR, "aligned_hits_overlay.png")
    plot_overlay(
        a_xy=a_xy,
        b_xy=b_xy_aligned,
        out_png=aligned_hits_png,
        title="對齊疊圖 (只畫命中點；A=橘, B對齊=紫)",
        invert_y=INVERT_Y,
    )

    # 輸出 mapping CSV
    out = B.copy()
    out["Row_aligned"]   = b_rc_aligned[:, 0]
    out["Col_aligned"]   = b_rc_aligned[:, 1]
    out["match_A_index"] = match_index
    out["A_ROI_X"]       = a_x
    out["A_ROI_Y"]       = a_y
    out["is_hit"]        = np.where(hit_mask, 1, 0)
    out_csv = os.path.join(OUTDIR, "AB_grid_mapping.csv")
    out.to_csv(out_csv, index=False, encoding="utf-8-sig")

    # 統計
    stats = dict(
        a_points=len(A),
        b_points=len(B),
        hits=int(hit_mask.sum()),
        hit_ratio=float(hit_mask.mean()),
        chosen_rot=rot,
        chosen_flip=flip,
        shift_r=dr,
        shift_c=dc,
        out_csv=out_csv,
        raw_overlay_png=raw_overlay_png,
        aligned_overlay_png=aligned_overlay_png,         # 三色格點疊圖
        aligned_hits_overlay_png=aligned_hits_png,       # 只畫命中點
    )
    with open(os.path.join(OUTDIR, "AB_grid_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print("[OK] 已輸出：", out_csv)
    return out_csv, stats


# ============================================================
# 執行入口
# ============================================================

if __name__ == "__main__":
    auto_match()
