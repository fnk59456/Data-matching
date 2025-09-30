import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def estimate_pitch_by_median_diff(x):
    x = np.sort(np.asarray(x, float))
    dx = np.diff(x)
    # 去掉極端離群（依資料調整百分位）
    lo, hi = np.percentile(dx, [10, 90])
    dx = dx[(dx >= lo) & (dx <= hi)]
    pitch = np.median(dx)
    print(f"  原始差分範圍: {np.min(dx):.1f} - {np.max(dx):.1f}")
    print(f"  過濾後差分範圍: {lo:.1f} - {hi:.1f}")
    print(f"  計算出的間距: {pitch:.1f}")
    return pitch

def estimate_pitch_by_range(x, target_cols=50):
    """基於數據範圍估算間距"""
    x_min, x_max = np.min(x), np.max(x)
    x_range = x_max - x_min
    pitch = x_range / (target_cols - 1)
    print(f"  基於範圍的間距: {pitch:.1f} (範圍: {x_range:.1f}, 目標列數: {target_cols})")
    return pitch

def create_range_aligned_grid(x, y, target_rows=30, target_cols=50):
    """創建範圍貼齊的網格系統"""
    x_min, x_max = np.min(x), np.max(x)
    y_min, y_max = np.min(y), np.max(y)
    
    # 計算間距
    pitch_x = (x_max - x_min) / (target_cols - 1)
    pitch_y = (y_max - y_min) / (target_rows - 1)
    
    # 網格邊界
    grid_x_min = x_min
    grid_x_max = x_min + pitch_x * (target_cols - 1)
    grid_y_min = y_min
    grid_y_max = y_min + pitch_y * (target_rows - 1)
    
    print(f"  網格邊界: X[{grid_x_min:.1f}, {grid_x_max:.1f}], Y[{grid_y_min:.1f}, {grid_y_max:.1f}]")
    print(f"  網格間距: X={pitch_x:.1f}, Y={pitch_y:.1f}")
    
    return pitch_x, pitch_y, grid_x_min, grid_y_min

def best_phase(x, pitch, n_coarse=200, n_fine=200):
    # 在 [0, pitch) 搜尋 φ，使取整殘差的中位數最小
    xs = np.asarray(x, float)
    # 粗掃
    phs = np.linspace(0, pitch, n_coarse, endpoint=False)
    def residual(phi):
        q = (xs - phi) / pitch
        return np.median(np.abs(q - np.round(q)))
    r = np.array([residual(phi) for phi in phs])
    phi0 = phs[np.argmin(r)]
    # 細掃（± pitch/n_coarse 範圍）
    span = pitch / n_coarse
    phs2 = np.linspace(phi0 - span, phi0 + span, n_fine)
    r2 = np.array([residual(phi) for phi in phs2])
    return phs2[np.argmin(r2)]

def quantize_to_grid(x, y, pitch_x, pitch_y, phi_x, phi_y):
    col = np.rint((x - phi_x) / pitch_x).astype(int)
    row = np.rint((y - phi_y) / pitch_y).astype(int)
    return row, col

def horizontal_flip(xy, cx):
    out = xy.copy()
    out[:,0] = 2*cx - out[:,0]
    return out

# ==== 主流程（簡化版） ====
print("載入數據...")
A = pd.read_csv("data/PAD.csv")[["ROI_X","ROI_Y"]].to_numpy(float)
B = pd.read_csv("data/PIG.csv")[["ROI_X","ROI_Y"]].to_numpy(float)
print(f"PAD數據: {len(A)}個點")
print(f"PIG數據: {len(B)}個點")

# 1) 強制水平翻轉 A 和 B
print("步驟1: 水平翻轉PAD和PIG數據")
# 使用PAD的中心作為翻轉中心
cx = np.median(A[:,0])
Af = horizontal_flip(A, cx)
Bf = horizontal_flip(B, cx)
print(f"翻轉中心X: {cx:.1f}")
print(f"PAD翻轉前範圍: X[{A[:,0].min():.1f}, {A[:,0].max():.1f}]")
print(f"PAD翻轉後範圍: X[{Af[:,0].min():.1f}, {Af[:,0].max():.1f}]")
print(f"PIG翻轉前範圍: X[{B[:,0].min():.1f}, {B[:,0].max():.1f}]")
print(f"PIG翻轉後範圍: X[{Bf[:,0].min():.1f}, {Bf[:,0].max():.1f}]")

# 2) 估 pitch（用翻轉後的 PAD）
print("步驟2: 估計PAD網格間距")
print("方法1: 中位數差分")
pitch_x_A_diff = estimate_pitch_by_median_diff(Af[:,0])
pitch_y_A_diff = estimate_pitch_by_median_diff(Af[:,1])
print("方法2: 基於範圍")
pitch_x_A_range = estimate_pitch_by_range(Af[:,0], 50)
pitch_y_A_range = estimate_pitch_by_range(Af[:,1], 30)
print("方法3: 範圍貼齊網格")
pitch_x_A, pitch_y_A, grid_x_min_A, grid_y_min_A = create_range_aligned_grid(Af[:,0], Af[:,1], 30, 50)
print(f"PAD間距: X={pitch_x_A:.1f}, Y={pitch_y_A:.1f}")

# 3) 估 B 的 pitch，取縮放 s 讓兩者一致
print("步驟3: 估計PIG網格間距並計算縮放")
print("方法1: 中位數差分")
pitch_x_B_diff = estimate_pitch_by_median_diff(Bf[:,0])
pitch_y_B_diff = estimate_pitch_by_median_diff(Bf[:,1])
print("方法2: 基於範圍")
pitch_x_B_range = estimate_pitch_by_range(Bf[:,0], 50)
pitch_y_B_range = estimate_pitch_by_range(Bf[:,1], 30)
print("方法3: 範圍貼齊網格")
pitch_x_B, pitch_y_B, grid_x_min_B, grid_y_min_B = create_range_aligned_grid(Bf[:,0], Bf[:,1], 30, 50)
print(f"PIG間距: X={pitch_x_B:.1f}, Y={pitch_y_B:.1f}")

# 計算縮放因子，使PIG與PAD的網格間距一致
s_x = pitch_x_A / pitch_x_B
s_y = pitch_y_A / pitch_y_B
s = np.median([s_x, s_y])  # 使用中位數作為統一縮放因子
print(f"縮放因子: X={s_x:.5f}, Y={s_y:.5f}, 統一={s:.5f}")

# 應用縮放
Bfs = np.column_stack([Bf[:,0]*s, Bf[:,1]*s])
print(f"縮放後PIG範圍: X[{Bfs[:,0].min():.1f}, {Bfs[:,0].max():.1f}], Y[{Bfs[:,1].min():.1f}, {Bfs[:,1].max():.1f}]")

# 4) 使用聯合範圍的網格原點
print("步驟4: 使用聯合範圍的網格原點")
# 計算翻轉後PAD和縮放後PIG的聯合範圍
combined_x_min = min(grid_x_min_A, Bfs[:,0].min())
combined_x_max = max(grid_x_min_A + pitch_x_A * 49, Bfs[:,0].max())
combined_y_min = min(grid_y_min_A, Bfs[:,1].min())
combined_y_max = max(grid_y_min_A + pitch_y_A * 29, Bfs[:,1].max())

# 重新計算網格間距以覆蓋聯合範圍
pitch_x_unified = (combined_x_max - combined_x_min) / 49
pitch_y_unified = (combined_y_max - combined_y_min) / 29

# 使用聯合範圍的原點
phi_x = combined_x_min
phi_y = combined_y_min

print(f"翻轉後PAD範圍: X[{grid_x_min_A:.1f}, {grid_x_min_A + pitch_x_A * 49:.1f}], Y[{grid_y_min_A:.1f}, {grid_y_min_A + pitch_y_A * 29:.1f}]")
print(f"PIG範圍: X[{Bfs[:,0].min():.1f}, {Bfs[:,0].max():.1f}], Y[{Bfs[:,1].min():.1f}, {Bfs[:,1].max():.1f}]")
print(f"聯合範圍: X[{combined_x_min:.1f}, {combined_x_max:.1f}], Y[{combined_y_min:.1f}, {combined_y_max:.1f}]")
print(f"統一網格間距: X={pitch_x_unified:.1f}, Y={pitch_y_unified:.1f}")
print(f"網格原點: X={phi_x:.1f}, Y={phi_y:.1f}")
print(f"網格邊界: X[{phi_x:.1f}, {phi_x + pitch_x_unified * 49:.1f}], Y[{phi_y:.1f}, {phi_y + pitch_y_unified * 29:.1f}]")

# 5) 量化到格點
print("步驟5: 量化到50x30網格")
rowA, colA = quantize_to_grid(Af[:,0], Af[:,1], pitch_x_unified, pitch_y_unified, phi_x, phi_y)
rowB, colB = quantize_to_grid(Bfs[:,0], Bfs[:,1], pitch_x_unified, pitch_y_unified, phi_x, phi_y)
print(f"量化前PAD網格範圍: Row {rowA.min()}-{rowA.max()}, Col {colA.min()}-{colA.max()}")
print(f"量化前PIG網格範圍: Row {rowB.min()}-{rowB.max()}, Col {colB.min()}-{colB.max()}")

# 6) 截在 50x30 內
print("步驟6: 過濾50x30範圍內的點")
H, W = 30, 50
maskA = (rowA>=0)&(rowA<H)&(colA>=0)&(colA<W)
maskB = (rowB>=0)&(rowB<H)&(colB>=0)&(colB<W)
rowA, colA = rowA[maskA], colA[maskA]
rowB, colB = rowB[maskB], colB[maskB]
Axy = Af[maskA]; Bxy = Bfs[maskB]
print(f"PAD有效點數: {len(rowA)}")
print(f"PIG有效點數: {len(rowB)}")

# 7) 一對一 + 距離門檻
print("步驟7: 一對一匹配和距離驗證")
A_map = {(r,c):i for i,(r,c) in enumerate(zip(rowA, colA))}
hit_idx_A = np.full(len(rowB), -1, int)
for i,(r,c) in enumerate(zip(rowB, colB)):
    hit_idx_A[i] = A_map.get((r,c), -1)

# 距離驗證（門檻可用 0.4 * min(pitch_x_unified, pitch_y_unified) 或你的 GUI 值）
th = 0.4 * min(pitch_x_unified, pitch_y_unified)
is_hit = np.zeros(len(rowB), bool)
dist = np.full(len(rowB), np.nan)
for i,j in enumerate(hit_idx_A):
    if j >= 0:
        d = np.hypot(Bxy[i,0]-Axy[j,0], Bxy[i,1]-Axy[j,1])
        dist[i] = d
        is_hit[i] = (d <= th)

hit_ratio = is_hit.mean()
print(f"距離門檻: {th:.1f}")
print(f"匹配結果: {is_hit.sum()}/{len(is_hit)} ({hit_ratio:.1%})")
print(f"縮放因子: {s:.5f}")
print(f"網格間距: X={pitch_x_unified:.1f}, Y={pitch_y_unified:.1f}")

# 輸出詳細統計
print("\n=== 詳細統計 ===")
print(f"PAD原始點數: {len(A)}")
print(f"PIG原始點數: {len(B)}")
print(f"PAD有效網格點數: {len(rowA)}")
print(f"PIG有效網格點數: {len(rowB)}")
print(f"成功匹配點數: {is_hit.sum()}")
print(f"匹配率: {hit_ratio:.1%}")

# 檢查網格覆蓋情況
print(f"\n=== 網格覆蓋情況 ===")
if len(rowA) > 0:
    print(f"PAD網格範圍: Row {rowA.min()}-{rowA.max()}, Col {colA.min()}-{colA.max()}")
    print(f"PAD網格密度: {len(rowA)}/{(rowA.max()-rowA.min()+1)*(colA.max()-colA.min()+1):.1%}")
else:
    print("PAD網格範圍: 無有效點")
    
if len(rowB) > 0:
    print(f"PIG網格範圍: Row {rowB.min()}-{rowB.max()}, Col {colB.min()}-{colB.max()}")
    print(f"PIG網格密度: {len(rowB)}/{(rowB.max()-rowB.min()+1)*(colB.max()-colB.min()+1):.1%}")
else:
    print("PIG網格範圍: 無有效點")

# 8) 計算位移量並進行座標轉換
print("\n步驟8: 計算位移量並進行座標轉換")

# 先定義網格邊界框座標
pad_box_x_min = grid_x_min_A
pad_box_y_min = grid_y_min_A
pad_box_x_max = grid_x_min_A + pitch_x_A * 49
pad_box_y_max = grid_y_min_A + pitch_y_A * 29

pig_box_x_min = grid_x_min_B * s
pig_box_y_min = grid_y_min_B * s
pig_box_x_max = grid_x_min_B * s + (pitch_x_B * s) * 49
pig_box_y_max = grid_y_min_B * s + (pitch_y_B * s) * 29

# 計算PAD和PIG網格邊界框的位移量
pad_center_x = (pad_box_x_min + pad_box_x_max) / 2
pad_center_y = (pad_box_y_min + pad_box_y_max) / 2
pig_center_x = (pig_box_x_min + pig_box_x_max) / 2
pig_center_y = (pig_box_y_min + pig_box_y_max) / 2

# 計算位移量 (讓PIG對齊到PAD)
dx = pad_center_x - pig_center_x
dy = pad_center_y - pig_center_y

print(f"PAD網格中心: ({pad_center_x:.1f}, {pad_center_y:.1f})")
print(f"PIG網格中心: ({pig_center_x:.1f}, {pig_center_y:.1f})")
print(f"位移量: dx={dx:.1f}, dy={dy:.1f}")

# 應用位移量到PIG數據
Bfs_aligned = np.column_stack([Bfs[:,0] + dx, Bfs[:,1] + dy])
print(f"對齊後PIG範圍: X[{Bfs_aligned[:,0].min():.1f}, {Bfs_aligned[:,0].max():.1f}], Y[{Bfs_aligned[:,1].min():.1f}, {Bfs_aligned[:,1].max():.1f}]")

# 重新計算對齊後的網格座標
rowA_aligned, colA_aligned = quantize_to_grid(Af[:,0], Af[:,1], pitch_x_unified, pitch_y_unified, phi_x, phi_y)
rowB_aligned, colB_aligned = quantize_to_grid(Bfs_aligned[:,0], Bfs_aligned[:,1], pitch_x_unified, pitch_y_unified, phi_x, phi_y)

# 過濾50x30範圍內的點
maskA_aligned = (rowA_aligned>=0)&(rowA_aligned<30)&(colA_aligned>=0)&(colA_aligned<50)
maskB_aligned = (rowB_aligned>=0)&(rowB_aligned<30)&(colB_aligned>=0)&(colB_aligned<50)
rowA_aligned, colA_aligned = rowA_aligned[maskA_aligned], colA_aligned[maskA_aligned]
rowB_aligned, colB_aligned = rowB_aligned[maskB_aligned], colB_aligned[maskB_aligned]
Axy_aligned = Af[maskA_aligned]
Bxy_aligned = Bfs_aligned[maskB_aligned]

print(f"對齊後PAD有效點數: {len(rowA_aligned)}")
print(f"對齊後PIG有效點數: {len(rowB_aligned)}")

# 重新進行一對一匹配
A_map_aligned = {(r,c):i for i,(r,c) in enumerate(zip(rowA_aligned, colA_aligned))}
hit_idx_A_aligned = np.full(len(rowB_aligned), -1, int)
for i,(r,c) in enumerate(zip(rowB_aligned, colB_aligned)):
    hit_idx_A_aligned[i] = A_map_aligned.get((r,c), -1)

# 距離驗證 - 使用實際物理距離閾值 (50-300um)
# 假設座標單位為微米，設定距離閾值範圍
distance_thresholds = [50, 100, 150, 200, 250, 300,350,400,450,500,550,600]  # 微米
print(f"測試不同距離閾值的匹配效果:")

best_threshold = 50
best_match_ratio = 0

for th_um in distance_thresholds:
    is_hit_th = np.zeros(len(rowB_aligned), bool)
    dist_th = np.full(len(rowB_aligned), np.nan)
    
    for i,j in enumerate(hit_idx_A_aligned):
        if j >= 0:
            d = np.hypot(Bxy_aligned[i,0]-Axy_aligned[j,0], Bxy_aligned[i,1]-Axy_aligned[j,1])
            dist_th[i] = d
            is_hit_th[i] = d <= th_um
    
    match_ratio_th = is_hit_th.mean()
    print(f"  距離閾值 {th_um}um: {is_hit_th.sum()}/{len(is_hit_th)} ({match_ratio_th:.1%})")
    
    if match_ratio_th > best_match_ratio:
        best_match_ratio = match_ratio_th
        best_threshold = th_um

print(f"\n最佳距離閾值: {best_threshold}um (匹配率: {best_match_ratio:.1%})")

# 使用最佳閾值進行最終匹配
is_hit_aligned = np.zeros(len(rowB_aligned), bool)
dist_aligned = np.full(len(rowB_aligned), np.nan)
for i,j in enumerate(hit_idx_A_aligned):
    if j >= 0:
        d = np.hypot(Bxy_aligned[i,0]-Axy_aligned[j,0], Bxy_aligned[i,1]-Axy_aligned[j,1])
        dist_aligned[i] = d
        is_hit_aligned[i] = d <= best_threshold

hit_ratio_aligned = is_hit_aligned.mean()
print(f"最終對齊後匹配率: {is_hit_aligned.sum()}/{len(is_hit_aligned)} ({hit_ratio_aligned:.1%})")

# 統計匹配點的距離分佈
if is_hit_aligned.sum() > 0:
    matched_distances = dist_aligned[is_hit_aligned]
    print(f"匹配點距離統計:")
    print(f"  最小距離: {matched_distances.min():.1f}um")
    print(f"  最大距離: {matched_distances.max():.1f}um")
    print(f"  平均距離: {matched_distances.mean():.1f}um")
    print(f"  中位數距離: {np.median(matched_distances):.1f}um")
    print(f"  標準差: {matched_distances.std():.1f}um")

# 9) 生成疊圖檢查
print("\n步驟9: 生成疊圖檢查")
fig, axes = plt.subplots(2, 3, figsize=(18, 12))
fig.suptitle('50x30網格一對一對齊檢查 (範圍貼齊)', fontsize=16)

# 原始數據疊圖
ax1 = axes[0, 0]
ax1.scatter(A[:, 0], A[:, 1], c='red', s=20, alpha=0.6, label='PAD原始')
ax1.scatter(B[:, 0], B[:, 1], c='blue', s=20, alpha=0.6, label='PIG原始')
ax1.set_title('原始數據疊圖')
ax1.set_xlabel('X座標')
ax1.set_ylabel('Y座標')
ax1.legend()
ax1.grid(True, alpha=0.3)
ax1.set_aspect('equal')

# 翻轉後數據疊圖
ax2 = axes[0, 1]
ax2.scatter(Af[:, 0], Af[:, 1], c='red', s=20, alpha=0.6, label='PAD翻轉後')
ax2.scatter(Bf[:, 0], Bf[:, 1], c='green', s=20, alpha=0.6, label='PIG翻轉後')
ax2.set_title('PAD和PIG翻轉後疊圖')
ax2.set_xlabel('X座標')
ax2.set_ylabel('Y座標')
ax2.legend()
ax2.grid(True, alpha=0.3)
ax2.set_aspect('equal')

# 縮放後數據疊圖 + 網格邊界
ax3 = axes[0, 2]
ax3.scatter(Af[:, 0], Af[:, 1], c='red', s=20, alpha=0.6, label='PAD翻轉後')
ax3.scatter(Bfs[:, 0], Bfs[:, 1], c='purple', s=20, alpha=0.6, label='PIG縮放後')

# 繪製PAD的50x30網格邊界 (紅色)
pad_box_x_min = grid_x_min_A
pad_box_y_min = grid_y_min_A
pad_box_x_max = grid_x_min_A + pitch_x_A * 49
pad_box_y_max = grid_y_min_A + pitch_y_A * 29
ax3.plot([pad_box_x_min, pad_box_x_max, pad_box_x_max, pad_box_x_min, pad_box_x_min],
         [pad_box_y_min, pad_box_y_min, pad_box_y_max, pad_box_y_max, pad_box_y_min],
         'r--', linewidth=2, alpha=0.8, label='PAD 50x30網格邊界')

# 繪製PIG的50x30網格邊界 (藍色，考慮縮放)
pig_box_x_min = grid_x_min_B * s
pig_box_y_min = grid_y_min_B * s
pig_box_x_max = grid_x_min_B * s + (pitch_x_B * s) * 49
pig_box_y_max = grid_y_min_B * s + (pitch_y_B * s) * 29
ax3.plot([pig_box_x_min, pig_box_x_max, pig_box_x_max, pig_box_x_min, pig_box_x_min],
         [pig_box_y_min, pig_box_y_min, pig_box_y_max, pig_box_y_max, pig_box_y_min],
         'b--', linewidth=2, alpha=0.8, label='PIG 50x30網格邊界 (縮放後)')

ax3.set_title('PAD與PIG翻轉縮放後疊圖 + 各自網格邊界')
ax3.set_xlabel('X座標')
ax3.set_ylabel('Y座標')
ax3.legend()
ax3.grid(True, alpha=0.3)
ax3.set_aspect('equal')

# 對齊後數據疊圖 + 匹配結果
ax4 = axes[1, 0]
ax4.scatter(Af[:, 0], Af[:, 1], c='red', s=20, alpha=0.6, label='PAD翻轉後')
ax4.scatter(Bfs_aligned[:, 0], Bfs_aligned[:, 1], c='purple', s=20, alpha=0.6, label='PIG對齊後')

# 繪製對齊後的統一網格邊界 (黑色)
aligned_box_x_min = min(pad_box_x_min, pig_box_x_min + dx)
aligned_box_y_min = min(pad_box_y_min, pig_box_y_min + dy)
aligned_box_x_max = max(pad_box_x_max, pig_box_x_max + dx)
aligned_box_y_max = max(pad_box_y_max, pig_box_y_max + dy)
ax4.plot([aligned_box_x_min, aligned_box_x_max, aligned_box_x_max, aligned_box_x_min, aligned_box_x_min],
         [aligned_box_y_min, aligned_box_y_min, aligned_box_y_max, aligned_box_y_max, aligned_box_y_min],
         'k-', linewidth=2, alpha=0.8, label='對齊後統一網格邊界')

# 繪製匹配的點對連線
if is_hit_aligned.sum() > 0:
    matched_A_idx = hit_idx_A_aligned[is_hit_aligned]
    matched_B_idx = np.where(is_hit_aligned)[0]
    for i, j in zip(matched_A_idx, matched_B_idx):
        ax4.plot([Axy_aligned[i,0], Bxy_aligned[j,0]], 
                [Axy_aligned[i,1], Bxy_aligned[j,1]], 
                'g-', alpha=0.3, linewidth=0.5)

ax4.set_title(f'對齊後疊圖 + 匹配連線 (閾值: {best_threshold}um, 匹配率: {hit_ratio_aligned:.1%})')
ax4.set_xlabel('X座標 (微米)')
ax4.set_ylabel('Y座標 (微米)')
ax4.legend()
ax4.grid(True, alpha=0.3)
ax4.set_aspect('equal')

# 網格座標疊圖
ax5 = axes[1, 1]
ax5.scatter(colA, rowA, c='red', s=20, alpha=0.6, label='PAD網格')
ax5.scatter(colB, rowB, c='blue', s=20, alpha=0.6, label='PIG網格')
ax5.set_title('網格座標疊圖')
ax5.set_xlabel('Col (0-49)')
ax5.set_ylabel('Row (0-29)')
ax5.legend()
ax5.grid(True, alpha=0.3)
ax5.set_xlim(-1, 50)
ax5.set_ylim(-1, 30)

# 對齊後匹配結果疊圖
ax6 = axes[1, 2]
# 未匹配的PAD點
unmatched_A_aligned_mask = np.ones(len(rowA_aligned), bool)
for j in hit_idx_A_aligned:
    if j >= 0:
        unmatched_A_aligned_mask[j] = False
ax6.scatter(colA_aligned[unmatched_A_aligned_mask], rowA_aligned[unmatched_A_aligned_mask], 
           c='lightcoral', s=20, alpha=0.6, label='PAD未匹配')
# 未匹配的PIG點
ax6.scatter(colB_aligned[~is_hit_aligned], rowB_aligned[~is_hit_aligned], 
           c='lightblue', s=20, alpha=0.6, label='PIG未匹配')
# 匹配的點
if is_hit_aligned.sum() > 0:
    matched_A_aligned_idx = hit_idx_A_aligned[is_hit_aligned]
    matched_B_aligned_idx = np.where(is_hit_aligned)[0]
    ax6.scatter(colA_aligned[matched_A_aligned_idx], rowA_aligned[matched_A_aligned_idx], 
               c='red', s=30, alpha=0.8, label='PAD匹配')
    ax6.scatter(colB_aligned[matched_B_aligned_idx], rowB_aligned[matched_B_aligned_idx], 
               c='blue', s=30, alpha=0.8, label='PIG匹配')
ax6.set_title(f'對齊後匹配結果 (閾值: {best_threshold}um, 匹配率: {hit_ratio_aligned:.1%})')
ax6.set_xlabel('Col (0-49)')
ax6.set_ylabel('Row (0-29)')
ax6.legend()
ax6.grid(True, alpha=0.3)
ax6.set_xlim(-1, 50)
ax6.set_ylim(-1, 30)

# 物理座標匹配結果 (移除重複定義)

plt.tight_layout()
plt.savefig('1to1_alignment_check.png', dpi=300, bbox_inches='tight')
print("疊圖已保存為: 1to1_alignment_check.png")
plt.show()

# 輸出匹配詳細信息
print(f"\n=== 匹配詳細信息 ===")
print(f"距離門檻: {th:.1f}")
if is_hit.sum() > 0:
    matched_distances = dist[is_hit]
    print(f"匹配點距離統計:")
    print(f"  最小距離: {matched_distances.min():.1f}")
    print(f"  最大距離: {matched_distances.max():.1f}")
    print(f"  平均距離: {matched_distances.mean():.1f}")
    print(f"  中位數距離: {np.median(matched_distances):.1f}")
    print(f"  標準差: {matched_distances.std():.1f}")
else:
    print("無匹配點")
