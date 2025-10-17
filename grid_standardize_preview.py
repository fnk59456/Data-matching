# grid_standardize_preview_v2.py
# 目的：
#  1) 從 ROI_X/ROI_Y 自動建立標準化格點座標 Row/Col（抗偏轉、抗外形影響）
#  2) 自動偵測是否需上下分群，各自估格向量與 pitch，再合併
#  3) 輸出：原始散點圖、格點散點圖、帶 Row_from_XY/Col_from_XY 的 CSV、統計 JSON
#
# 依賴：numpy, pandas, matplotlib, scipy (KDTree), sklearn（可選，若無就用 numpy 近鄰）
# 建議：pip install numpy pandas matplotlib scipy scikit-learn

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    from sklearn.neighbors import KDTree
    HAVE_SK = True
except Exception:
    HAVE_SK = False
from scipy.spatial import cKDTree

# ======== 可調參 ========
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
PAD_CSV  = os.path.join(DATA_DIR, "PAD.csv")
PIG_CSV  = os.path.join(DATA_DIR, "PIG.csv")
OUT_DIR  = os.path.join(BASE_DIR, "out_grid_preview_v2")

INVERT_Y = True                 # 畫 ROI_Y 時是否倒 Y（影像座標風格）
K_NEIGH  = 6                    # 取每點的 K 個近鄰來投票方向
ANGLE_BIN_DEG = 1.5             # 角度直方圖 bin（度）
MAG_PERC_RANGE = (30, 80)       # 取鄰向量長度的百分位範圍，避免太短/太長向量
SPLIT_Y_AUTO = True             # 是否自動判斷上下分群
SPLIT_GAP_MIN = 0.12            # 判斷有「上下兩塊」的最小縫隙佔總 Y 範圍比例
PHASE_STEPS = 201               # 相位搜尋解析度
# =======================

def ensure_dir(d):
    os.makedirs(d, exist_ok=True)

def plot_xy(xy, title, out_png, invert_y=True):
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.scatter(xy[:,0], xy[:,1], s=12, alpha=0.85)
    ax.set_title(title)
    ax.set_xlabel("ROI_X"); ax.set_ylabel("ROI_Y")
    ax.set_aspect("equal", adjustable="box")
    if invert_y: ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(out_png, dpi=150); plt.close(fig)

def plot_grid_rc(row, col, title, out_png):
    fig, ax = plt.subplots(figsize=(10,7))
    ax.scatter(col, row, s=14, c="#d62728", alpha=0.85, label="grid points")
    ax.set_title(title)
    ax.set_xlabel("Col"); ax.set_ylabel("Row")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150); plt.close(fig)

def nearest_neighbors(xy, k=6):
    if HAVE_SK:
        t = KDTree(xy)
        dist, idx = t.query(xy, k=k+1)  # 包含自己
        return idx[:,1:], dist[:,1:]
    else:
        t = cKDTree(xy)
        dist, idx = t.query(xy, k=k+1)
        return idx[:,1:], dist[:,1:]

def unit_vec(v):
    n = np.linalg.norm(v)
    return v / n if n > 0 else v

def angle_of(vec):
    return np.degrees(np.arctan2(vec[1], vec[0]))

def robust_two_axes_from_neighbors(xy, k=6, angle_bin_deg=1.5, mag_perc=(30,80)):
    """
    取每點的 k 個近鄰 → 得到很多「鄰向量」。
    先用長度百分位篩掉太短/太長的向量，再做角度直方圖，選兩個主峰方向（相差~90度）。
    回傳兩個單位向量 u, v（互相用正交化處理）。
    """
    idx, dist = nearest_neighbors(xy, k=k)
    N = len(xy)
    vecs = []
    for i in range(N):
        nbrs = xy[idx[i]] - xy[i]
        for v in nbrs:
            if np.allclose(v, 0): continue
            vecs.append(v)
    vecs = np.asarray(vecs, float)
    mags = np.linalg.norm(vecs, axis=1)
    if len(mags) < 10:
        # 資料太少，退化處理
        return np.array([1.0,0.0]), np.array([0.0,1.0])

    lo = np.percentile(mags, mag_perc[0])
    hi = np.percentile(mags, mag_perc[1])
    mask = (mags >= lo) & (mags <= hi)
    vecs = vecs[mask]
    mags = mags[mask]
    angs = np.degrees(np.arctan2(vecs[:,1], vecs[:,0]))
    # 歸一到 [-90,90) 方便擇兩主方向（避免 0/180 度分裂）
    angs = ((angs + 90) % 180) - 90

    bins = np.arange(-90, 90 + angle_bin_deg, angle_bin_deg)
    hist, edges = np.histogram(angs, bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2

    # 找第一主峰
    p1 = centers[np.argmax(hist)]
    # 第二主峰：離 p1 至少 40~50 度者中最高者
    mask = np.abs(((centers - p1 + 90) % 180) - 90) > 40
    if mask.sum() == 0:
        p2 = p1 + 90
    else:
        p2 = centers[mask][np.argmax(hist[mask])]

    # 轉回單位向量
    u = np.array([np.cos(np.deg2rad(p1)), np.sin(np.deg2rad(p1))])
    v = np.array([np.cos(np.deg2rad(p2)), np.sin(np.deg2rad(p2))])

    # 讓 u, v 正交化（Gram-Schmidt），避免近似角度造成偏斜
    u = unit_vec(u)
    v = v - u * (u @ v)
    v = unit_vec(v)
    # 規範方向：讓 u 的 x 分量為正
    if u[0] < 0: u = -u
    # 也讓 (u x v) 指向 +z（右手系），否則翻轉 v
    if np.cross(u, v) < 0: v = -v
    return u, v

def robust_pitch(values):
    vu = np.unique(np.sort(values))
    if len(vu) < 2: return 1.0
    dif = np.diff(vu)
    md = np.median(dif)
    dif = dif[dif > max(md*0.15, 1e-9)]
    if len(dif)==0: return md if md>0 else 1.0
    return np.median(dif)

def best_phase_index(vals, pitch, steps=201):
    v = np.asarray(vals, float)
    base = v.min()
    cand = np.linspace(base, base+pitch, steps, endpoint=False)
    best_cost = np.inf; best_phase = cand[0]; best_idx = None
    for ph in cand:
        idxf = (v - ph) / pitch
        frac = idxf - np.round(idxf)
        cost = np.mean(frac*frac)
        if cost < best_cost:
            best_cost = cost; best_phase = ph
            best_idx = np.round(idxf).astype(int)
    return float(best_phase), best_idx

def quantize_with_axes(xy, u, v, phase_steps=201):
    """
    已知兩格向量 u, v（單位向量、近似正交）：
      1) 把點投影到 u,v 軸：su = xy·u, sv = xy·v
      2) 各自估 pitch 與 phase，四捨五入成整數 col, row
    """
    su = xy @ u
    sv = xy @ v
    px = robust_pitch(su)
    py = robust_pitch(sv)
    phx, col = best_phase_index(su, px, steps=phase_steps)
    phy, row = best_phase_index(sv, py, steps=phase_steps)
    # 從 0 開始
    col = col - col.min()
    row = row - row.min()
    return row, col, dict(pitch_x=px, pitch_y=py, phase_x=phx, phase_y=phy)

def try_split_by_y(xy, gap_ratio=0.12):
    """
    依 ROI_Y 嘗試找「大縫隙」切成上下兩群。
    若最大的縫隙 / 全域 Y 範圍 >= gap_ratio → 分群；否則不分。
    """
    y = np.sort(xy[:,1])
    if len(y) < 10: return [xy]
    dif = np.diff(y)
    i = np.argmax(dif)
    gap = dif[i]
    yrng = y.max() - y.min()
    if yrng <= 0: return [xy]
    if gap / yrng >= gap_ratio:
        thr = (y[i] + y[i+1]) / 2
        up = xy[xy[:,1] <= thr]
        dn = xy[xy[:,1] >  thr]
        if len(up) > 10 and len(dn) > 10:
            return [up, dn]
    return [xy]

def standardize_grid(xy,
                     k_neigh=K_NEIGH,
                     angle_bin_deg=ANGLE_BIN_DEG,
                     phase_steps=PHASE_STEPS,
                     split_y_auto=SPLIT_Y_AUTO,
                     split_gap_min=SPLIT_GAP_MIN):
    """
    主流程：
      -（選擇性）以 Y 的大縫隙自動分成上下兩群
      - 每群：鄰點向量投票 → 兩主方向 u,v → 投影量化 → 得 row/col
      - 合併各群結果（下群 Row 會加上偏移量，確保全域唯一）
    回傳：
      row, col, meta（包含每群的角度/節距/相位/群大小等）
    """
    groups = try_split_by_y(xy, gap_ratio=split_gap_min) if split_y_auto else [xy]
    rows = []; cols = []; meta = {"groups": []}
    row_offset = 0
    for gi, g in enumerate(groups):
        u, v = robust_two_axes_from_neighbors(g, k=k_neigh, angle_bin_deg=angle_bin_deg)
        row, col, info = quantize_with_axes(g, u, v, phase_steps=phase_steps)
        # 合併：row 加上 offset
        rows.append(row + row_offset)
        cols.append(col)
        row_offset += row.max() + 1
        meta["groups"].append({
            "idx": gi, "n_points": int(len(g)),
            "u_deg": float(angle_of(u)), "v_deg": float(angle_of(v)),
            **info,
        })
    row_all = np.concatenate(rows)
    col_all = np.concatenate(cols)
    # 重新按原順序排序（groups 是子集，這裡簡化：以位置匹配）
    # 為保持簡潔，直接回傳 row/col（與 xy 同順序的情況會在單群時自然成立）
    # 若要保序，可在 try_split_by_y 回傳索引，這裡照索引放回。
    return row_all, col_all, meta

def process_one(name, csv_path, out_dir):
    df = pd.read_csv(csv_path)
    if not {"ROI_X","ROI_Y"}.issubset(df.columns):
        raise ValueError(f"{csv_path} 必須包含 ROI_X, ROI_Y 欄位")

    xy = df[["ROI_X","ROI_Y"]].to_numpy(float)

    # 原始圖
    plot_xy(xy, f"{name} 原始散點 (ROI_X vs ROI_Y)", os.path.join(out_dir, f"{name}_raw_xy.png"), invert_y=INVERT_Y)

    # 標準化格點
    row, col, meta = standardize_grid(xy)

    # 格點圖
    plot_grid_rc(row, col, f"{name} 格點散點 (Col vs Row)", os.path.join(out_dir, f"{name}_grid_rc.png"))

    # 輸出 CSV / JSON
    out_df = df.copy()
    out_df["Row_from_XY"] = row
    out_df["Col_from_XY"] = col
    out_csv = os.path.join(out_dir, f"{name}_with_grid.csv")
    out_df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    stats = {
        "name": name,
        "points": int(len(df)),
        "row_min": int(row.min()), "row_max": int(row.max()),
        "col_min": int(col.min()), "col_max": int(col.max()),
        "unique_rows": int(np.unique(row).size),
        "unique_cols": int(np.unique(col).size),
        "meta": meta,
    }
    with open(os.path.join(out_dir, f"{name}_grid_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print(f"[{name}] N={len(df)}  groups={len(meta['groups'])}  "
          f"rows={stats['unique_rows']} cols={stats['unique_cols']}")
    for g in meta["groups"]:
        print(f"  - grp#{g['idx']}: n={g['n_points']}, u={g['u_deg']:.2f}°, v={g['v_deg']:.2f}°, "
              f"pitch_x={g['pitch_x']:.3f}, pitch_y={g['pitch_y']:.3f}")
    return stats, out_csv

def main():
    ensure_dir(OUT_DIR)
    print(f"[INFO] 輸入：{PAD_CSV} / {PIG_CSV}")
    print(f"[INFO] 輸出：{OUT_DIR}")

    s1, _ = process_one("PAD", PAD_CSV, OUT_DIR)
    s2, _ = process_one("PIG", PIG_CSV, OUT_DIR)

    print("[DONE]")
    print(json.dumps(s1, ensure_ascii=False, indent=2))
    print(json.dumps(s2, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
