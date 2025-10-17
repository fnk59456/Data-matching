# align_pig_to_pad.py
# -*- coding: utf-8 -*-
"""
產出：
  data/PIG_to_PAD_mapping.csv
  data/overlay.png
  data/heatmap.png
  data/arrows.png

執行：
  py align_pig_to_pad.py
或帶參數：
  py align_pig_to_pad.py --pad data/PAD.csv --pig data/PIG.csv --outdir data --invert-y --arrow-sample 300
"""

import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ---------- KDTree：優先使用 SciPy，找不到再退回 scikit-learn ----------
try:
    from scipy.spatial import cKDTree as KDTree       # pip install scipy
except Exception:  # noqa: BLE001
    from sklearn.neighbors import KDTree              # pip install scikit-learn

# ================= Core utilities =================
def convert_to_grid_coordinates(pts: np.ndarray, grid_size: float = 1000.0):
    """將連續座標轉換為離散網格座標"""
    min_x, max_x = pts[:, 0].min(), pts[:, 0].max()
    min_y, max_y = pts[:, 1].min(), pts[:, 1].max()
    
    # 轉換為網格座標
    grid_x = ((pts[:, 0] - min_x) / grid_size).astype(int)
    grid_y = ((pts[:, 1] - min_y) / grid_size).astype(int)
    
    return np.column_stack([grid_x, grid_y])

def create_row_col_mapping(pre_df: pd.DataFrame, post_df: pd.DataFrame, 
                          grid_size: float = 1000.0, max_distance: float = 2000.0):
    """建立Row/Col對應關係"""
    pre_pts = pre_df[['ROI_X', 'ROI_Y']].values
    post_pts = post_df[['ROI_X', 'ROI_Y']].values
    
    # 轉換為網格座標
    pre_grid = convert_to_grid_coordinates(pre_pts, grid_size)
    post_grid = convert_to_grid_coordinates(post_pts, grid_size)
    
    # 建立網格到原始資料的映射
    pre_grid_to_idx = {}
    for i, (row, col) in enumerate(pre_grid):
        key = (row, col)
        if key not in pre_grid_to_idx:
            pre_grid_to_idx[key] = []
        pre_grid_to_idx[key].append(i)
    
    # 建立對應關係
    mapping_results = []
    unmatched_count = 0
    
    for i, (row, col) in enumerate(post_grid):
        key = (row, col)
        best_match = None
        best_distance = float('inf')
        
        if key in pre_grid_to_idx:
            # 找到對應的PAD點
            pad_indices = pre_grid_to_idx[key]
            for j in pad_indices:
                distance = np.linalg.norm(post_pts[i] - pre_pts[j])
                if distance < best_distance and distance < max_distance:
                    best_distance = distance
                    best_match = j
        else:
            # 如果網格中沒有對應點，尋找最近的點
            distances = np.linalg.norm(pre_pts - post_pts[i], axis=1)
            closest_idx = np.argmin(distances)
            if distances[closest_idx] < max_distance:
                best_match = closest_idx
                best_distance = distances[closest_idx]
        
        if best_match is not None:
            mapping_results.append({
                'post_idx': i,
                'pre_idx': best_match,
                'distance': best_distance,
                'grid_row': row,
                'grid_col': col
            })
        else:
            unmatched_count += 1
    
    return mapping_results, unmatched_count

def robust_icp_with_outlier_detection(source: np.ndarray, target: np.ndarray,
                                    max_iters: int = 100, 
                                    outlier_threshold: float = 3.0,
                                    trim_fraction: float = 0.95):
    """帶異常值檢測的魯棒ICP"""
    pts = source.copy()
    A = np.eye(2)
    t = np.zeros(2)
    prev_error = np.inf
    
    for iteration in range(max_iters):
        # 找到最近鄰
        idxs, dists = kd_match(pts, target)
        
        # 異常值檢測
        mean_dist = np.mean(dists)
        std_dist = np.std(dists)
        outlier_mask = dists > (mean_dist + outlier_threshold * std_dist)
        
        # 使用trim_fraction保留最佳匹配
        m = max(3, int(len(dists) * trim_fraction))
        keep = np.argpartition(dists, m-1)[:m]
        
        # 擬合仿射變換
        A_new, t_new = fit_affine(source[keep], target[idxs[keep]])
        pts = apply_affine(source, A_new, t_new)
        
        # 計算誤差
        current_error = float(np.mean(dists[keep]))
        
        # 檢查收斂
        if abs(prev_error - current_error) < 1e-6:
            break
        prev_error = current_error
        A, t = A_new, t_new
    
    # 最終匹配
    idxs, dists = kd_match(pts, target)
    return A, t, idxs, dists
def fit_affine(from_pts: np.ndarray, to_pts: np.ndarray):
    """Solve 2D affine via least squares. Returns A (2x2) and t (2,)."""
    n = from_pts.shape[0]
    X = np.hstack([from_pts, np.ones((n, 1))])  # (n,3)
    Y = to_pts                                   # (n,2)
    W, _, _, _ = np.linalg.lstsq(X, Y, rcond=None)  # (3,2)
    W = W.T  # (2,3)
    A = W[:, :2]
    t = W[:, 2]
    return A, t

def apply_affine(pts: np.ndarray, A: np.ndarray, t: np.ndarray):
    return (pts @ A.T) + t

def kd_match(src_pts: np.ndarray, dst_pts: np.ndarray):
    """For each src point, find nearest in dst. Returns indices and distances."""
    tree = KDTree(dst_pts)
    dists, idxs = tree.query(src_pts, k=1)
    # SciPy 回傳 (dist, idx)；sklearn 回傳 (dists, idxs) -> 皆能如此轉成扁平陣列
    return np.asarray(idxs).ravel(), np.asarray(dists).ravel()

def icp_affine(source: np.ndarray, target: np.ndarray,
               max_iters=60, trim_fraction=0.95, tol=1e-6):
    """Robust affine ICP with trimming."""
    pts = source.copy()
    A = np.eye(2)
    t = np.zeros(2)
    prev = np.inf
    for _ in range(max_iters):
        idxs, dists = kd_match(pts, target)
        m = max(3, int(len(dists) * trim_fraction))
        keep = np.argpartition(dists, m-1)[:m]
        A_new, t_new = fit_affine(source[keep], target[idxs[keep]])
        pts = apply_affine(source, A_new, t_new)
        err = float(np.mean(dists[keep]))
        A, t = A_new, t_new
        if abs(prev - err) < tol:
            break
        prev = err
    idxs, dists = kd_match(pts, target)
    return A, t, idxs, dists

def normalize_points(pts: np.ndarray):
    """Center to centroid and scale by RMS radius."""
    c = pts.mean(axis=0)
    centered = pts - c
    scale = np.sqrt((centered**2).sum(axis=1).mean()) + 1e-12
    return centered / scale, c, scale

def apply_flip(pts: np.ndarray, mode="none"):
    out = pts.copy()
    if mode in ("h", "hv"):  # 水平翻轉
        out[:, 0] = -out[:, 0]
    if mode in ("v", "hv"):  # 垂直翻轉
        out[:, 1] = -out[:, 1]
    return out

def try_flips_and_align(post: np.ndarray, pre: np.ndarray, flips=("none","h","v","hv")):
    """Try flip hypotheses; return the best by mean error in original coords."""
    pre_n, pre_c, pre_s = normalize_points(pre)
    best = None
    for mode in flips:
        post_flip = apply_flip(post, mode)
        post_n, post_c, post_s = normalize_points(post_flip)
        # 使用改進的魯棒ICP演算法
        A_n, t_n, idxs, _ = robust_icp_with_outlier_detection(post_n, pre_n, 
                                                             max_iters=100, 
                                                             outlier_threshold=2.5,
                                                             trim_fraction=0.90)
        # map affine back to original coordinates: pre ≈ post_flip @ A + t
        A = (pre_s * A_n) / post_s
        t = pre_c + pre_s * t_n - (post_c @ A.T)
        post_to_pre = (post_flip @ A.T) + t
        err = np.linalg.norm(post_to_pre - pre[idxs], axis=1)
        mean_err = float(err.mean())
        if (best is None) or (mean_err < best["mean_err"]):
            best = dict(mode=mode, A=A, t=t, idxs=idxs, dists=err, mean_err=mean_err)
    return best

# ================= Visualization =================
def plot_overlay(pre_xy, pig_xy, flip_mode, A, t, out_png, invert_y=False, show=True):
    pig_flip = apply_flip(pig_xy, flip_mode)
    pig_mapped = apply_affine(pig_flip, A, t)

    plt.figure(figsize=(9, 9))
    plt.scatter(pre_xy[:, 0], pre_xy[:, 1], s=6, c="blue", alpha=0.45, label="PAD（翻前原始）")
    plt.scatter(pig_mapped[:, 0], pig_mapped[:, 1], s=6, c="red",  alpha=0.45, label="PIG（翻轉+仿射後）")
    plt.legend()
    plt.xlabel("X"); plt.ylabel("Y")
    plt.title(f"PIG→PAD Overlay（flip = {flip_mode}）")
    plt.axis("equal")
    if invert_y:
        plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    if show: plt.show()
    plt.close()

def plot_heatmap(pig_mapped_xy, dists, out_png, invert_y=False, show=True):
    plt.figure(figsize=(9, 9))
    sc = plt.scatter(pig_mapped_xy[:, 0], pig_mapped_xy[:, 1], c=dists, cmap="viridis", s=8)
    plt.colorbar(sc, label="距離誤差")
    plt.xlabel("X"); plt.ylabel("Y")
    plt.title("PIG 誤差熱圖（翻轉+仿射後）")
    plt.axis("equal")
    if invert_y:
        plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    if show: plt.show()
    plt.close()

def plot_arrows(pig_mapped_xy, mapped_pre, out_png, sample=300, invert_y=False, show=True, seed=0):
    rng = np.random.default_rng(seed)
    n = len(pig_mapped_xy)
    take = min(sample, n)
    idx = rng.choice(n, size=take, replace=False)

    plt.figure(figsize=(9, 9))
    plt.scatter(mapped_pre[:, 0], mapped_pre[:, 1], s=6, c="blue", alpha=0.45, label="PAD 最近鄰")
    plt.scatter(pig_mapped_xy[:, 0], pig_mapped_xy[:, 1], s=6, c="red",  alpha=0.45, label="PIG 變換後")

    for i in idx:
        dx = mapped_pre[i, 0] - pig_mapped_xy[i, 0]
        dy = mapped_pre[i, 1] - pig_mapped_xy[i, 1]
        plt.arrow(pig_mapped_xy[i, 0], pig_mapped_xy[i, 1], dx, dy,
                  color="gray", alpha=0.35, head_width=50, length_includes_head=True)

    plt.legend()
    plt.xlabel("X"); plt.ylabel("Y")
    plt.title("PIG→PAD 對應箭頭圖（抽樣）")
    plt.axis("equal")
    if invert_y:
        plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    if show: plt.show()
    plt.close()

def plot_grid_mapping(pre_df, post_df, mapping_results, out_png, grid_size=1000, invert_y=False, show=True):
    """繪製Row/Col網格對應圖"""
    plt.figure(figsize=(12, 8))
    
    # 繪製PAD點（藍色）
    plt.scatter(pre_df['ROI_X'], pre_df['ROI_Y'], s=8, c="blue", alpha=0.6, label="PAD 原始點")
    
    # 繪製PIG點（紅色）
    plt.scatter(post_df['ROI_X'], post_df['ROI_Y'], s=8, c="red", alpha=0.6, label="PIG 原始點")
    
    # 繪製網格線
    pre_pts = pre_df[['ROI_X', 'ROI_Y']].values
    post_pts = post_df[['ROI_X', 'ROI_Y']].values
    all_pts = np.vstack([pre_pts, post_pts])
    
    min_x, max_x = all_pts[:, 0].min(), all_pts[:, 0].max()
    min_y, max_y = all_pts[:, 1].min(), all_pts[:, 1].max()
    
    # 繪製網格線
    x_grid = np.arange(min_x, max_x + grid_size, grid_size)
    y_grid = np.arange(min_y, max_y + grid_size, grid_size)
    
    for x in x_grid:
        plt.axvline(x, color='gray', alpha=0.3, linewidth=0.5)
    for y in y_grid:
        plt.axhline(y, color='gray', alpha=0.3, linewidth=0.5)
    
    # 繪製對應關係
    for mapping in mapping_results[:100]:  # 只顯示前100個對應關係
        post_idx = mapping['post_idx']
        pre_idx = mapping['pre_idx']
        distance = mapping['distance']
        
        if distance < 5000:  # 只顯示距離較近的對應
            plt.plot([post_pts[post_idx, 0], pre_pts[pre_idx, 0]], 
                    [post_pts[post_idx, 1], pre_pts[pre_idx, 1]], 
                    'g-', alpha=0.4, linewidth=0.8)
    
    plt.legend()
    plt.xlabel("X"); plt.ylabel("Y")
    plt.title(f"Row/Col網格對應圖 (網格大小: {grid_size})")
    plt.axis("equal")
    if invert_y:
        plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    if show: plt.show()
    plt.close()

def plot_alignment_comparison(pre_xy, post_xy, mode, A, t, out_png, invert_y=False, show=True):
    """繪製配準前後對比圖"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
    
    # 配準前
    ax1.scatter(pre_xy[:, 0], pre_xy[:, 1], s=6, c="blue", alpha=0.6, label="PAD")
    ax1.scatter(post_xy[:, 0], post_xy[:, 1], s=6, c="red", alpha=0.6, label="PIG")
    ax1.set_xlabel("X"); ax1.set_ylabel("Y")
    ax1.set_title("配準前")
    ax1.legend()
    ax1.axis("equal")
    if invert_y:
        ax1.invert_yaxis()
    
    # 配準後
    post_flip = apply_flip(post_xy, mode)
    post_mapped = apply_affine(post_flip, A, t)
    
    ax2.scatter(pre_xy[:, 0], pre_xy[:, 1], s=6, c="blue", alpha=0.6, label="PAD")
    ax2.scatter(post_mapped[:, 0], post_mapped[:, 1], s=6, c="red", alpha=0.6, label="PIG (配準後)")
    ax2.set_xlabel("X"); ax2.set_ylabel("Y")
    ax2.set_title(f"配準後 (翻轉模式: {mode})")
    ax2.legend()
    ax2.axis("equal")
    if invert_y:
        ax2.invert_yaxis()
    
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    if show: plt.show()
    plt.close()

def plot_overlay_with_transparency(pre_xy, post_xy, mode, A, t, out_png, 
                                 invert_y=False, show=True, alpha_base=0.3):
    """繪製帶透明度的疊加圖，透明度反映配準品質"""
    pig_flip = apply_flip(post_xy, mode)
    pig_mapped = apply_affine(pig_flip, A, t)
    
    # 計算每個PIG點到最近PAD點的距離
    from scipy.spatial import cKDTree
    tree = cKDTree(pre_xy)
    distances, _ = tree.query(pig_mapped)
    
    # 根據距離計算透明度（距離越小，透明度越高，疊加效果越好）
    max_dist = np.percentile(distances, 95)  # 使用95百分位數作為最大距離
    normalized_dist = np.clip(distances / max_dist, 0, 1)
    alphas = alpha_base + (1 - alpha_base) * (1 - normalized_dist)  # 距離越小，alpha越大
    
    plt.figure(figsize=(12, 8))
    
    # 繪製PAD點（固定透明度）
    plt.scatter(pre_xy[:, 0], pre_xy[:, 1], s=8, c="blue", alpha=0.4, 
                label="PAD（翻前原始）", edgecolors='none')
    
    # 繪製PIG點（根據配準品質調整透明度）
    scatter = plt.scatter(pig_mapped[:, 0], pig_mapped[:, 1], s=8, c="red", 
                         alpha=alphas, label="PIG（翻轉+仿射後）", edgecolors='none')
    
    plt.legend()
    plt.xlabel("ROI_X"); plt.ylabel("ROI_Y")
    plt.title(f"PIG→PAD 疊加視覺化（透明度反映配準品質）")
    plt.axis("equal")
    if invert_y:
        plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    if show: plt.show()
    plt.close()

def plot_density_overlay(pre_xy, post_xy, mode, A, t, out_png, 
                        invert_y=False, show=True, bins=50):
    """繪製密度疊加圖，顯示點雲密度分佈"""
    pig_flip = apply_flip(post_xy, mode)
    pig_mapped = apply_affine(pig_flip, A, t)
    
    plt.figure(figsize=(12, 8))
    
    # 計算2D直方圖
    all_x = np.concatenate([pre_xy[:, 0], pig_mapped[:, 0]])
    all_y = np.concatenate([pre_xy[:, 1], pig_mapped[:, 1]])
    
    x_min, x_max = all_x.min(), all_x.max()
    y_min, y_max = all_y.min(), all_y.max()
    
    # 計算PAD密度
    pad_hist, x_edges, y_edges = np.histogram2d(pre_xy[:, 0], pre_xy[:, 1], 
                                              bins=bins, range=[[x_min, x_max], [y_min, y_max]])
    
    # 計算PIG密度
    pig_hist, _, _ = np.histogram2d(pig_mapped[:, 0], pig_mapped[:, 1], 
                                   bins=bins, range=[[x_min, x_max], [y_min, y_max]])
    
    # 計算疊加密度
    overlay_hist = pad_hist + pig_hist
    
    # 繪製密度圖
    extent = [x_edges[0], x_edges[-1], y_edges[0], y_edges[-1]]
    plt.imshow(overlay_hist.T, origin='lower', extent=extent, 
               cmap='Blues', alpha=0.7, interpolation='bilinear')
    
    # 添加原始點
    plt.scatter(pre_xy[:, 0], pre_xy[:, 1], s=4, c="blue", alpha=0.6, 
                label="PAD 原始點")
    plt.scatter(pig_mapped[:, 0], pig_mapped[:, 1], s=4, c="red", alpha=0.6, 
                label="PIG 配準後")
    
    plt.colorbar(label="點密度")
    plt.legend()
    plt.xlabel("ROI_X"); plt.ylabel("ROI_Y")
    plt.title("PIG→PAD 密度疊加圖")
    plt.axis("equal")
    if invert_y:
        plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    if show: plt.show()
    plt.close()

def plot_quality_heatmap(pre_xy, post_xy, mode, A, t, out_png, 
                        invert_y=False, show=True, grid_size=1000):
    """繪製配準品質熱圖"""
    pig_flip = apply_flip(post_xy, mode)
    pig_mapped = apply_affine(pig_flip, A, t)
    
    # 計算每個PIG點到最近PAD點的距離
    from scipy.spatial import cKDTree
    tree = cKDTree(pre_xy)
    distances, _ = tree.query(pig_mapped)
    
    plt.figure(figsize=(12, 8))
    
    # 繪製品質熱圖
    scatter = plt.scatter(pig_mapped[:, 0], pig_mapped[:, 1], c=distances, 
                        cmap='RdYlGn_r', s=12, alpha=0.8, edgecolors='none')
    
    # 添加PAD點作為參考
    plt.scatter(pre_xy[:, 0], pre_xy[:, 1], s=6, c="blue", alpha=0.3, 
                label="PAD 參考點")
    
    plt.colorbar(scatter, label="配準距離")
    plt.legend()
    plt.xlabel("ROI_X"); plt.ylabel("ROI_Y")
    plt.title("PIG→PAD 配準品質熱圖（綠色=良好，紅色=較差）")
    plt.axis("equal")
    if invert_y:
        plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    if show: plt.show()
    plt.close()

def create_annotated_rawdata(pig_df, mapping_results, out_csv):
    """創建帶有配準標記的原始資料格式輸出"""
    annotated_df = pig_df.copy()
    
    # 添加配準相關欄位
    annotated_df["is_matched"] = False
    annotated_df["match_quality"] = "Unknown"
    annotated_df["corresponding_pad_index"] = -1
    annotated_df["alignment_distance"] = np.nan
    annotated_df["match_confidence"] = 0.0
    
    # 標記成功配準的點
    for mapping in mapping_results:
        post_idx = mapping['post_idx']
        pre_idx = mapping['pre_idx']
        distance = mapping['distance']
        
        annotated_df.loc[post_idx, "is_matched"] = True
        annotated_df.loc[post_idx, "corresponding_pad_index"] = pre_idx
        annotated_df.loc[post_idx, "alignment_distance"] = distance
        
        # 計算配準信心度
        if distance < 1000:
            confidence = 1.0
            quality = "Excellent"
        elif distance < 2000:
            confidence = 0.8
            quality = "Good"
        elif distance < 5000:
            confidence = 0.6
            quality = "Fair"
        else:
            confidence = 0.3
            quality = "Poor"
        
        annotated_df.loc[post_idx, "match_confidence"] = confidence
        annotated_df.loc[post_idx, "match_quality"] = quality
    
    # 保存結果
    annotated_df.to_csv(out_csv, index=False)
    return annotated_df

def create_alignment_statistics_report(out_df, out_csv):
    """創建配準統計報告"""
    stats_data = []
    
    # 基本統計
    total_points = len(out_df)
    well_aligned = out_df["is_well_aligned"].sum()
    perfect_matches = (out_df["final_match_status"] == "Perfect").sum() if "final_match_status" in out_df.columns else 0
    good_matches = (out_df["final_match_status"] == "Good").sum() if "final_match_status" in out_df.columns else 0
    poor_matches = (out_df["final_match_status"] == "Poor").sum() if "final_match_status" in out_df.columns else 0
    
    # 距離統計
    mean_distance = out_df["dist_after_affine"].mean()
    median_distance = out_df["dist_after_affine"].median()
    std_distance = out_df["dist_after_affine"].std()
    min_distance = out_df["dist_after_affine"].min()
    max_distance = out_df["dist_after_affine"].max()
    
    # 品質分佈
    quality_counts = out_df["alignment_quality"].value_counts().to_dict()
    
    stats_data.append({
        "統計項目": "總點數",
        "數值": total_points,
        "百分比": "100%"
    })
    
    stats_data.append({
        "統計項目": "良好配準點數",
        "數值": well_aligned,
        "百分比": f"{well_aligned/total_points*100:.1f}%"
    })
    
    if "final_match_status" in out_df.columns:
        stats_data.append({
            "統計項目": "完美配準點數",
            "數值": perfect_matches,
            "百分比": f"{perfect_matches/total_points*100:.1f}%"
        })
        
        stats_data.append({
            "統計項目": "良好配準點數",
            "數值": good_matches,
            "百分比": f"{good_matches/total_points*100:.1f}%"
        })
        
        stats_data.append({
            "統計項目": "配準不佳點數",
            "數值": poor_matches,
            "百分比": f"{poor_matches/total_points*100:.1f}%"
        })
    
    stats_data.append({
        "統計項目": "平均配準距離",
        "數值": f"{mean_distance:.2f}",
        "百分比": ""
    })
    
    stats_data.append({
        "統計項目": "中位數配準距離",
        "數值": f"{median_distance:.2f}",
        "百分比": ""
    })
    
    stats_data.append({
        "統計項目": "配準距離標準差",
        "數值": f"{std_distance:.2f}",
        "百分比": ""
    })
    
    stats_data.append({
        "統計項目": "最小配準距離",
        "數值": f"{min_distance:.2f}",
        "百分比": ""
    })
    
    stats_data.append({
        "統計項目": "最大配準距離",
        "數值": f"{max_distance:.2f}",
        "百分比": ""
    })
    
    # 品質分佈
    for quality, count in quality_counts.items():
        stats_data.append({
            "統計項目": f"{quality}品質點數",
            "數值": count,
            "百分比": f"{count/total_points*100:.1f}%"
        })
    
    # 保存統計報告
    stats_df = pd.DataFrame(stats_data)
    stats_df.to_csv(out_csv, index=False, encoding='utf-8-sig')
    return stats_df

# ================= Main pipeline =================
def run(pad_csv, pig_csv, out_dir, invert_y=False, arrow_sample=300, 
        grid_size=1000, max_distance=2000, use_grid_mapping=True):
    os.makedirs(out_dir, exist_ok=True)

    # Load data
    pad_df = pd.read_csv(pad_csv)
    pig_df = pd.read_csv(pig_csv)
    pre = pad_df[["ROI_X","ROI_Y"]].to_numpy()
    post = pig_df[["ROI_X","ROI_Y"]].to_numpy()

    print(f"載入資料: PAD {len(pre)} 點, PIG {len(post)} 點")

    # 方法1: 傳統仿射配準
    print("執行傳統仿射配準...")
    best = try_flips_and_align(post, pre, flips=("none","h","v","hv"))
    mode, A, t, idxs, dists = best["mode"], best["A"], best["t"], best["idxs"], best["dists"]

    # 方法2: Row/Col網格對應（如果啟用）
    grid_mapping_results = None
    unmatched_count = 0
    if use_grid_mapping:
        print("執行Row/Col網格對應...")
        grid_mapping_results, unmatched_count = create_row_col_mapping(
            pad_df, pig_df, grid_size=grid_size, max_distance=max_distance)
        print(f"網格對應結果: {len(grid_mapping_results)} 個對應, {unmatched_count} 個未匹配")

    # Build mapping table
    mapped_pre = pre[idxs]
    out_df = pig_df.copy()
    out_df["PAD_nearest_x"] = mapped_pre[:,0]
    out_df["PAD_nearest_y"] = mapped_pre[:,1]
    out_df["PAD_index"] = idxs
    out_df["dist_after_affine"] = dists
    out_df["flip_mode_used"] = mode
    out_df["A00"] = A[0,0]; out_df["A01"] = A[0,1]; out_df["A10"] = A[1,0]; out_df["A11"] = A[1,1]
    out_df["t0"] = t[0]; out_df["t1"] = t[1]
    
    # 添加配準品質標記
    # 計算配準品質指標
    mean_dist = np.mean(dists)
    std_dist = np.std(dists)
    quality_threshold = mean_dist + 2 * std_dist  # 2倍標準差作為品質閾值
    
    # 標記配準品質
    out_df["alignment_quality"] = ["High" if d < mean_dist else "Medium" if d < quality_threshold else "Low" for d in dists]
    out_df["is_well_aligned"] = dists < quality_threshold
    out_df["alignment_score"] = np.clip(1.0 - (dists / quality_threshold), 0, 1)  # 0-1分數
    
    # 添加網格對應資訊
    if grid_mapping_results:
        grid_matches = [m['pre_idx'] for m in grid_mapping_results]
        grid_distances = [m['distance'] for m in grid_mapping_results]
        out_df["grid_matched"] = [i in [m['post_idx'] for m in grid_mapping_results] for i in range(len(out_df))]
        out_df["grid_distance"] = [grid_distances[grid_matches.index(i)] if i in grid_matches else np.nan for i in range(len(out_df))]
        
        # 綜合配準狀態
        out_df["final_match_status"] = [
            "Perfect" if (out_df.iloc[i]["is_well_aligned"] and out_df.iloc[i]["grid_matched"]) else
            "Good" if (out_df.iloc[i]["is_well_aligned"] or out_df.iloc[i]["grid_matched"]) else
            "Poor" if not out_df.iloc[i]["is_well_aligned"] else "Unknown"
            for i in range(len(out_df))
        ]
    else:
        # 僅基於仿射配準的狀態
        out_df["final_match_status"] = [
            "Good" if out_df.iloc[i]["is_well_aligned"] else "Poor"
            for i in range(len(out_df))
        ]
    
    mapping_csv = os.path.join(out_dir, "PIG_to_PAD_mapping.csv")
    out_df.to_csv(mapping_csv, index=False)
    
    # 創建帶有配準標記的原始資料格式輸出
    annotated_rawdata_csv = os.path.join(out_dir, "PIG_annotated_rawdata.csv")
    if grid_mapping_results:
        create_annotated_rawdata(pig_df, grid_mapping_results, annotated_rawdata_csv)
        print(f"已生成帶配準標記的原始資料: {annotated_rawdata_csv}")
    
    # 創建配準統計報告
    stats_report_csv = os.path.join(out_dir, "alignment_statistics.csv")
    create_alignment_statistics_report(out_df, stats_report_csv)
    print(f"已生成配準統計報告: {stats_report_csv}")

    # Coordinates for plots
    pig_flip = apply_flip(post, mode)
    pig_mapped = apply_affine(pig_flip, A, t)

    # Plots
    overlay_png = os.path.join(out_dir, "overlay.png")
    heatmap_png = os.path.join(out_dir, "heatmap.png")
    arrows_png = os.path.join(out_dir, "arrows.png")
    comparison_png = os.path.join(out_dir, "alignment_comparison.png")
    grid_png = os.path.join(out_dir, "grid_mapping.png")
    
    # 新增的疊加視覺化
    transparency_overlay_png = os.path.join(out_dir, "transparency_overlay.png")
    density_overlay_png = os.path.join(out_dir, "density_overlay.png")
    quality_heatmap_png = os.path.join(out_dir, "quality_heatmap.png")

    print("生成視覺化圖表...")
    plot_overlay(pre, post, mode, A, t, overlay_png, invert_y=invert_y, show=False)
    plot_heatmap(pig_mapped, dists, heatmap_png, invert_y=invert_y, show=False)
    plot_arrows(pig_mapped, mapped_pre, arrows_png, sample=arrow_sample, invert_y=invert_y, show=False)
    plot_alignment_comparison(pre, post, mode, A, t, comparison_png, invert_y=invert_y, show=False)
    
    # 新增的疊加視覺化
    plot_overlay_with_transparency(pre, post, mode, A, t, transparency_overlay_png, 
                                 invert_y=invert_y, show=False)
    plot_density_overlay(pre, post, mode, A, t, density_overlay_png, 
                        invert_y=invert_y, show=False)
    plot_quality_heatmap(pre, post, mode, A, t, quality_heatmap_png, 
                        invert_y=invert_y, show=False)
    
    if grid_mapping_results:
        plot_grid_mapping(pad_df, pig_df, grid_mapping_results, grid_png, 
                          grid_size=grid_size, invert_y=invert_y, show=False)

    # Stats summary
    well_aligned_count = out_df["is_well_aligned"].sum()
    total_points = len(out_df)
    alignment_success_rate = well_aligned_count / total_points * 100
    
    stats = dict(
        flip_mode=mode,
        total_points=total_points,
        well_aligned_points=well_aligned_count,
        alignment_success_rate=f"{alignment_success_rate:.1f}%",
        median_dist=float(np.median(dists)),
        mean_dist=float(np.mean(dists)),
        p95_dist=float(np.quantile(dists, 0.95)),
        min_dist=float(np.min(dists)),
        max_dist=float(np.max(dists)),
        A00=A[0,0], A01=A[0,1], A10=A[1,0], A11=A[1,1],
        t0=t[0], t1=t[1],
        mapping_csv=mapping_csv,
        annotated_rawdata_csv=annotated_rawdata_csv if grid_mapping_results else None,
        stats_report_csv=stats_report_csv,
        overlay_png=overlay_png,
        heatmap_png=heatmap_png,
        arrows_png=arrows_png,
        comparison_png=comparison_png,
        transparency_overlay_png=transparency_overlay_png,
        density_overlay_png=density_overlay_png,
        quality_heatmap_png=quality_heatmap_png,
        grid_png=grid_png if grid_mapping_results else None,
        grid_matches=len(grid_mapping_results) if grid_mapping_results else 0,
        unmatched_count=unmatched_count,
        grid_size=grid_size,
        max_distance=max_distance
    )
    return stats

def parse_args():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    default_data = os.path.join(base_dir, "data")
    p = argparse.ArgumentParser(description="PIG→PAD 仿射配準 + 最近鄰對應 + 可視化")
    p.add_argument("--pad",    default=os.path.join(default_data, "PAD.csv"), help="翻前 PAD.csv")
    p.add_argument("--pig",    default=os.path.join(default_data, "PIG.csv"), help="翻後 PIG.csv")
    p.add_argument("--outdir", default=default_data, help="輸出資料夾")
    p.add_argument("--invert-y", action="store_true", help="圖像 Y 軸向下")
    p.add_argument("--arrow-sample", type=int, default=300, help="箭頭圖抽樣數量")
    p.add_argument("--grid-size", type=float, default=1000, help="網格大小")
    p.add_argument("--max-distance", type=float, default=2000, help="最大匹配距離")
    p.add_argument("--no-grid", action="store_true", help="停用網格對應")
    return p.parse_args()

if __name__ == "__main__":
    args = parse_args()
    stats = run(args.pad, args.pig, args.outdir, 
                invert_y=args.invert_y, 
                arrow_sample=args.arrow_sample,
                grid_size=args.grid_size,
                max_distance=args.max_distance,
                use_grid_mapping=not args.no_grid)
    print("[Done]")
    for k, v in stats.items():
        print(f"{k}: {v}")
