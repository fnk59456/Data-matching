# gui_align_and_match_split.py
# 左側 PAD，右側 PIG；支援 FlipX，Flip 後維持已選 PAD/PIG 對點重合；GridSpec 版面不遮住圖

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, TextBox
from matplotlib.gridspec import GridSpec
from scipy.spatial import cKDTree

# ======== 可調參數 ========
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
PAD_CSV  = os.path.join(DATA_DIR, "roi_pad.csv")
PIG_CSV  = os.path.join(DATA_DIR, "roi_pig.csv")
OUT_DIR  = os.path.join(BASE_DIR, "out_gui_align_split")

INVERT_Y       = True      # 影像座標：Y 向下
DEFAULT_THRESH = 600.0     # 比對距離門檻
POINT_SIZE     = 12        # 點大小
ALPHA          = 0.9
show_original = True
auto_hide_original_after_align = True
# =========================

os.makedirs(OUT_DIR, exist_ok=True)

# 讀資料
pad_df = pd.read_csv(PAD_CSV)
pig_df = pd.read_csv(PIG_CSV)
if not {"ROI_X","ROI_Y"}.issubset(pad_df.columns):
    raise ValueError("PAD.csv 缺 ROI_X, ROI_Y")
if not {"ROI_X","ROI_Y"}.issubset(pig_df.columns):
    raise ValueError("PIG.csv 缺 ROI_X, ROI_Y")

PAD = pad_df[["ROI_X","ROI_Y"]].to_numpy(float)
PIG = pig_df[["ROI_X","ROI_Y"]].to_numpy(float)

# -------- 狀態 --------
offset        = np.array([0.0, 0.0])   # PIG 平移
flip_x        = False                  # 是否水平翻轉
flip_y        = False                  # 是否垂直翻轉
pad_pick      = None                   # 已選的 PAD 座標
pig_pick_idx  = None                   # 已選 PIG 的「原始索引」(很重要！)
thresh        = DEFAULT_THRESH
matches       = None                   # 比對結果
PIG_aligned   = PIG.copy()

# ======== 版面：2 張圖 + 右側窄控制欄 ========
plt.close("all")
fig = plt.figure(figsize=(15, 10))
# 調整GridSpec，減少中間空白，縮小右側控制面板
gs = GridSpec(nrows=1, ncols=3, width_ratios=[1.0, 1.0, 0.25], figure=fig, 
              left=0.05, right=0.98, top=0.88, bottom=0.12, wspace=0.02)

ax_pad = fig.add_subplot(gs[0,0])
ax_pig = fig.add_subplot(gs[0,1])
ax_ctrl = fig.add_subplot(gs[0,2])
ax_ctrl.axis("off")  # 控制欄不用座標軸

# PAD 視圖
ax_pad.set_title("PAD - Left click one PAD baseline point", fontsize=12, pad=8)
ax_pad.set_xlabel("X", fontsize=11); ax_pad.set_ylabel("Y", fontsize=11)
ax_pad.set_aspect("equal", adjustable="box")
if INVERT_Y: ax_pad.invert_yaxis()
sc_pad  = ax_pad.scatter(PAD[:,0], PAD[:,1], s=POINT_SIZE, c="tab:red", alpha=ALPHA, label="PAD")
sel_pad = ax_pad.scatter([], [], s=80, c="gold", edgecolors="black", linewidths=1.0, zorder=5, label="selected PAD")
# 將圖例移到視窗外，調整位置
ax_pad.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=10, frameon=True, fancybox=True, shadow=True)

# PIG 視圖
ax_pig.set_title("PIG - Right click one PIG baseline point", fontsize=12, pad=8)
ax_pig.set_xlabel("X", fontsize=11); ax_pig.set_ylabel("Y", fontsize=11)
ax_pig.set_aspect("equal", adjustable="box")
if INVERT_Y: ax_pig.invert_yaxis()
sc_pig          = ax_pig.scatter(PIG[:,0], PIG[:,1], s=POINT_SIZE, c="tab:blue", alpha=ALPHA, label="PIG_original")
sc_pig_aligned  = ax_pig.scatter([], [], s=POINT_SIZE, c="purple", alpha=0.9, label="PIG_aligned")
sc_hits         = ax_pig.scatter([], [], s=POINT_SIZE+8, facecolors="none", edgecolors="#00cc66", linewidths=1.3, label="hit")
sc_miss         = ax_pig.scatter([], [], s=POINT_SIZE+8, facecolors="none", edgecolors="#ff7f0e", linewidths=1.3, label="miss")
sc_pad_on_pig   = ax_pig.scatter([], [], s=POINT_SIZE, c="tab:blue", alpha=ALPHA, label="PAD")
sel_pig_disp    = ax_pig.scatter([], [], s=80, c="cyan", edgecolors="black", linewidths=1.0, zorder=5, label="selected PIG")
# 將圖例移到視窗外，調整位置
ax_pig.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=10, frameon=True, fancybox=True, shadow=True)

# 右側控制面板（用本軸內相對座標）- 縮小版本
def add_box(ax, y, h=0.05):  # 進一步縮小按鈕高度，增加間距
    return ax.inset_axes([0.05, y, 0.90, h])

def add_textbox(ax, y, h=0.08):  # 縮小TextBox高度
    return ax.inset_axes([0.05, y, 0.90, h])

# 控制面板標題 - 縮小字體


# 調整控制面板佈局，縮小間距，特別處理TextBox
# 使用無標籤的TextBox，並添加獨立的標籤文字
tb_thresh   = TextBox(add_textbox(ax_ctrl, 0.66), "", initial=str(DEFAULT_THRESH))
# 添加獨立的標籤文字 - 縮小字體
thresh_label = ax_ctrl.text(0.5, 0.76, "Distance Threshold", ha='center', va='top', 
                           fontsize=9, fontweight='bold', transform=ax_ctrl.transAxes)

# 按鈕組 - 配準控制 (向下移動，避免遮擋圖例，增加垂直間距)
btn_match   = Button(add_box(ax_ctrl, 0.58), "MATCH", color='lightblue')
btn_reset   = Button(add_box(ax_ctrl, 0.50), "RESET", color='lightcoral')

# 分隔線1
sep1 = ax_ctrl.axhline(y=0.67, xmin=0.1, xmax=0.9, color='gray', alpha=0.5, linewidth=0.8)

# 按鈕組 - 輸出控制  
btn_save    = Button(add_box(ax_ctrl, 0.42), "CSV_OUTPUT", color='lightgreen')

# 分隔線2
sep2 = ax_ctrl.axhline(y=0.61, xmin=0.1, xmax=0.9, color='gray', alpha=0.5, linewidth=0.8)

# 按鈕組 - 變換控制
btn_flipx   = Button(add_box(ax_ctrl, 0.34), "HORIZONTAL FLIP", color='lightyellow')
btn_flipy   = Button(add_box(ax_ctrl, 0.30), "VERTICAL FLIP", color='lightpink')
btn_fit     = Button(add_box(ax_ctrl, 0.22), "FIT VIEW", color='lightgray')

# 分隔線3
sep3 = ax_ctrl.axhline(y=0.45, xmin=0.1, xmax=0.9, color='gray', alpha=0.5, linewidth=0.8)

# 按鈕組 - 顯示控制
btn_toggle_orig = Button(add_box(ax_ctrl, 0.14), "SHOW/HIDE ORIG", color='lightcyan')

# 將資訊文字置中，增強視覺效果，調整位置避免與標題重疊
info_text = fig.text(0.5, 0.92, "", fontsize=11, ha='center', fontweight='bold', 
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="lightblue", alpha=0.8))

# ========= 幫手函式 =========
def on_resize(event):
    """處理視窗縮放時的佈局調整"""
    if event is None:
        return
    # 確保控制面板元素不會超出邊界
    fig.canvas.draw_idle()

def do_fit_view(event=None):
    axes_fit_points(ax_pad, PAD, margin=0.06, invert_y=INVERT_Y)
    # 右邊用目前的 base/aligned 聯集
    base = apply_flip(PIG, flip_x=flip_x, flip_y=flip_y)
    union = np.vstack([base, base + offset]) if len(base) else base
    axes_fit_points(ax_pig, union, margin=0.06, invert_y=INVERT_Y)
    if pig_pick_idx is not None:
        pt = PIG[pig_pick_idx:pig_pick_idx+1]
        pt = apply_flip(pt, flip_x=flip_x, flip_y=flip_y)
        pt = pt + offset
        ensure_point_visible(ax_pig, pt.ravel(), pad_ratio=0.08, invert_y=INVERT_Y)
    fig.canvas.draw_idle()

def pad_center_x():
    return float(np.mean(PAD[:,0]))

def apply_flip(points, flip_x=False, flip_y=False):
    """以 PAD 的中心為鏡像軸翻轉 points（真正用於計算/顯示/輸出）"""
    out = points.copy()
    
    if flip_x:
        cx = float(np.mean(PAD[:, 0]))
        out[:, 0] = 2 * cx - out[:, 0]
    
    if flip_y:
        cy = float(np.mean(PAD[:, 1]))
        out[:, 1] = 2 * cy - out[:, 1]
    
    return out

def apply_flip_x(points):
    """向後兼容的水平翻轉函數"""
    return apply_flip(points, flip_x=True, flip_y=False)

def nearest_point(points, xy):
    d2 = np.sum((points - xy)**2, axis=1)
    idx = int(np.argmin(d2))
    return idx

def update_info():
    msg = f"offset = ({offset[0]:.1f}, {offset[1]:.1f}) | threshold = {thresh:.1f} | FlipX = {flip_x} | FlipY = {flip_y}"
    if matches is not None:
        hit = int((matches['dist'] <= thresh).sum())
        msg += f" | hit = {hit}/{len(PIG)}"
    info_text.set_text(msg)

def recompute_aligned_cloud():
    """更新 PIG 原始/對齊點雲；視窗僅依 PIG_aligned 調整，不理會原始藍點。"""
    global PIG_aligned

    # 1) 計算 base 與對齊點雲
    base = apply_flip(PIG, flip_x=flip_x, flip_y=flip_y)
    PIG_aligned = base + offset

    # 2) 更新散點
    sc_pig.set_offsets(base)                 # 藍點 = 原始(考慮 flip)
    sc_pig_aligned.set_offsets(PIG_aligned)  # 紫點 = 對齊後
    update_original_visibility()             # 是否顯示藍點

    # 3) 視窗只以「對齊後」為準（不再用原始/對齊聯集）
    if len(PIG_aligned):
        axes_fit_points(ax_pig, PIG_aligned, margin=0.06, invert_y=INVERT_Y)

    # 4) 若有選到對點，確保該點可見（會在現有視窗內做小幅擴張）
    if pig_pick_idx is not None:
        pt = PIG[pig_pick_idx:pig_pick_idx+1]
        pt = apply_flip(pt, flip_x=flip_x, flip_y=flip_y)
        pt = pt + offset
        ensure_point_visible(ax_pig, pt.ravel(), pad_ratio=0.08, invert_y=INVERT_Y)

    # 5) 鎖定目前視窗，避免 autoscale 之後又亂跳
    ax_pig.set_autoscale_on(False)
    ax_pig.set_xlim(ax_pig.get_xlim())
    ax_pig.set_ylim(ax_pig.get_ylim())



def keep_pair_aligned_after_flip():
    """
    已經選了 pad_pick 與 pig_pick_idx 的情況下，切換 Flip 後重算 offset，
    以維持這對點仍然重合。
    """
    global offset
    if pad_pick is None or pig_pick_idx is None:
        # 沒有基準點：單純刷新雲
        recompute_aligned_cloud()
        return
    pig_orig = PIG[pig_pick_idx : pig_pick_idx + 1]       # (1,2)
    pig_after = apply_flip(pig_orig, flip_x=flip_x, flip_y=flip_y)
    offset[:] = pad_pick - pig_after.ravel()              # 讓 pig_after + offset == pad_pick
    recompute_aligned_cloud()

def clear_match_layer():
    sc_hits.set_offsets(np.empty((0,2)))
    sc_miss.set_offsets(np.empty((0,2)))
    sc_pad_on_pig.set_offsets(np.empty((0,2)))

def refresh_selected_pig_marker():
    """右圖高亮當前選到的 PIG（以當前 flip / offset 轉成顯示座標之後標記）"""
    if pig_pick_idx is None:
        sel_pig_disp.set_offsets(np.empty((0, 2)))
        return
    pt = PIG[pig_pick_idx : pig_pick_idx + 1]
    pt = apply_flip(pt, flip_x=flip_x, flip_y=flip_y)
    pt = pt + offset
    sel_pig_disp.set_offsets(pt)

# ========= 事件 =========
def on_click(event):
    global pad_pick, pig_pick_idx, offset
    if event.inaxes is None or event.button != 1:
        return
    xy = np.array([event.xdata, event.ydata], float)
    if xy[0] is None or xy[1] is None:
        return

    if event.inaxes == ax_pad:
        # 選 PAD
        idx = nearest_point(PAD, xy)
        pad_pick = PAD[idx].copy()
        sel_pad.set_offsets([pad_pick])
        update_info(); fig.canvas.draw_idle()
    elif event.inaxes == ax_pig:
        # 需要先選 PAD
        if pad_pick is None:
            return
        # 在「目前顯示的 PIG（已 flip+offset）」上找最近點，但要回推到原始索引
        # 先組出目前顯示的 PIG
        disp = apply_flip(PIG, flip_x=flip_x, flip_y=flip_y)
        disp = disp + offset
        idx = nearest_point(disp, xy)
        pig_pick_idx = idx

        # 讓這顆（套用 flip 後）對齊 PAD
        base = PIG[pig_pick_idx:pig_pick_idx+1]
        base = apply_flip(base, flip_x=flip_x, flip_y=flip_y)
        offset[:] = pad_pick - base.ravel()

        recompute_aligned_cloud()
        refresh_selected_pig_marker()
        clear_match_layer()
        update_info(); fig.canvas.draw_idle()

def on_thresh_submit(text):
    global thresh
    try:
        v = float(text)
        if v <= 0: raise ValueError
        thresh = v
    except Exception:
        thresh = DEFAULT_THRESH
        tb_thresh.set_val(str(DEFAULT_THRESH))
    update_info(); fig.canvas.draw_idle()

def do_match(event=None):
    global matches
    tree = cKDTree(PAD)
    dist, idx = tree.query(PIG_aligned, k=1)
    is_hit = dist <= thresh
    
    # 先創建matches
    matches = {"pad_index": idx, "dist": dist, "is_hit": is_hit}
    
    # 在右邊顯示所有點，用不同顏色區分
    # 1. 匹配的PIG點（綠色實心）
    hit_pig_points = PIG_aligned[is_hit]
    sc_hits.set_offsets(hit_pig_points)
    
    # 2. 未匹配的PIG點（橘色實心）
    miss_pig_points = PIG_aligned[~is_hit]
    sc_miss.set_offsets(miss_pig_points)
    
    # 3. 未匹配的PAD點（藍色）- 在PIG座標系中顯示
    # 找出所有PAD點中，沒有被任何PIG點匹配到的點
    hit_pad_indices = set(matches["pad_index"][is_hit])  # 被匹配的PAD點索引
    all_pad_indices = set(range(len(PAD)))  # 所有PAD點索引
    miss_pad_indices = list(all_pad_indices - hit_pad_indices)  # 未匹配的PAD點索引
    miss_pad_points = PAD[miss_pad_indices]
    sc_pad_on_pig.set_offsets(miss_pad_points)
    
    update_info(); fig.canvas.draw_idle()

def do_reset(event=None):
    global offset, flip_x, flip_y, pad_pick, pig_pick_idx, matches
    offset[:] = 0.0
    flip_x = False
    flip_y = False
    pad_pick = None
    pig_pick_idx = None
    matches = None
    sel_pad.set_offsets(np.empty((0,2)))
    sel_pig_disp.set_offsets(np.empty((0,2)))
    recompute_aligned_cloud()
    clear_match_layer()
    update_info(); fig.canvas.draw_idle()

def on_toggle_original(event=None):
    # 直接切換藍點 artist 的可見性，與 show_original 同步
    global show_original
    vis = not sc_pig.get_visible()
    sc_pig.set_visible(vis)
    show_original = vis
    fig.canvas.draw_idle()

def do_save(event=None):
    """
    輸出 CSV：包含
      - PIG 原始
      - PIG 翻轉後（若 flip_x=True 才會不同）
      - PIG 對齊後（翻轉 + offset）
      - 最近 PAD 與距離/是否命中
    """
    if matches is None:
        print("尚未比對（請先 MATCH）")
        return
    out = pig_df.copy()
    base = apply_flip(PIG, flip_x=flip_x, flip_y=flip_y)
    out["PIG_X"] = PIG[:, 0]
    out["PIG_Y"] = PIG[:, 1]
    out["PIG_X_flip"] = base[:, 0]                 # 翻轉後（若未 flip 則等於原始）
    out["PIG_Y_flip"] = base[:, 1]
    out["PIG_X_aligned"] = PIG_aligned[:, 0]       # 翻轉 + offset
    out["PIG_Y_aligned"] = PIG_aligned[:, 1]
    out["nearest_PAD_index"] = matches["pad_index"]
    out["nearest_PAD_X"] = PAD[matches["pad_index"], 0]
    out["nearest_PAD_Y"] = PAD[matches["pad_index"], 1]
    out["distance"] = matches["dist"]
    out["is_hit"] = matches["is_hit"].astype(int)
    out_csv = os.path.join(OUT_DIR, "PIG_to_PAD_gui_mapping_split.csv")
    out.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"[輸出] {out_csv}")
    
    # 生成合併的hit數據
    create_merged_hit_data(out, matches)
    
    # 生成包含所有數據的合併文件
    create_merged_all_data(out, matches)
    
    # 生成右側圖聯集數據
    create_merged_union_data(out, matches)

def create_merged_hit_data(pig_mapping_df, matches):
    """
    創建合併的hit數據，將PAD和PIG中成功匹配的點合併在一起
    只保留原始數據，不包含映射內容
    """
    print("\n=== 生成合併的hit數據 ===")
    
    # 獲取hit的PIG點索引
    hit_mask = matches["is_hit"]
    hit_pig_indices = np.where(hit_mask)[0]
    hit_pad_indices = matches["pad_index"][hit_mask]
    
    print(f"命中點數量: {len(hit_pig_indices)}")
    
    if len(hit_pig_indices) == 0:
        print("沒有命中點，無法生成合併數據")
        return
    
    # 修正：使用正確的索引方式
    # hit_pig_indices 是PIG在原始數據中的索引
    # hit_pad_indices 是對應的PAD在原始數據中的索引
    
    # 獲取hit的PIG原始數據
    hit_pig_data = pig_df.iloc[hit_pig_indices].copy()
    
    # 獲取對應的PAD原始數據
    hit_pad_data = pad_df.iloc[hit_pad_indices].copy()
    
    # 重置索引以便合併
    hit_pad_data = hit_pad_data.reset_index(drop=True)
    hit_pig_data = hit_pig_data.reset_index(drop=True)
    
    # 為檔名和座標添加前綴，AI分類欄位維持原始名稱，但重複欄位需要區分來源
    pad_columns = {}
    for col in hit_pad_data.columns:
        if col in ['Filename', 'ROI_X', 'ROI_Y']:
            pad_columns[col] = f"PAD_{col}"
        else:
            pad_columns[col] = col  # AI分類欄位維持原始名稱
    
    hit_pad_data = hit_pad_data.rename(columns=pad_columns)
    
    pig_columns = {}
    for col in hit_pig_data.columns:
        if col in ['Filename', 'ROI_X', 'ROI_Y']:
            pig_columns[col] = f"PIG_{col}"
        else:
            # 檢查是否會造成重複欄位
            if col in hit_pad_data.columns:
                pig_columns[col] = f"PIG_{col}"  # 重複欄位加前綴
            else:
                pig_columns[col] = col  # 不重複的AI分類欄位維持原始名稱
    
    hit_pig_data = hit_pig_data.rename(columns=pig_columns)
    
    # 合併PAD和PIG數據
    merged_data = pd.concat([hit_pad_data, hit_pig_data], axis=1)
    
    # 重新排列欄位順序：基本資訊在前，AI分類在後
    # 獲取所有欄位
    all_columns = list(merged_data.columns)
    
    # 分離基本資訊欄位（檔名、座標、尺寸）
    basic_info_cols = []
    ai_classification_cols = []
    
    for col in all_columns:
        if col in ['PAD_Filename', 'PAD_ROI_X', 'PAD_ROI_Y', 'PIG_Filename', 'PIG_ROI_X', 'PIG_ROI_Y']:
            basic_info_cols.append(col)
        elif col in ['width', 'height', 'angle', 'PIG_width', 'PIG_height', 'PIG_angle']:
            basic_info_cols.append(col)
        else:
            ai_classification_cols.append(col)
    
    # 重新排列：基本資訊在前，AI分類在後
    new_columns = basic_info_cols + ai_classification_cols
    
    # 重新排列數據
    merged_data = merged_data[new_columns]
    
    # 添加匹配信息
    merged_data["match_distance"] = matches["dist"][hit_mask]
    merged_data["match_quality"] = "High" if np.mean(matches["dist"][hit_mask]) < thresh * 0.5 else "Medium"
    
    # 保存合併數據
    merged_csv = os.path.join(OUT_DIR, "merged_hit_data.csv")
    merged_data.to_csv(merged_csv, index=False, encoding="utf-8-sig")
    
    print(f"[輸出] 合併的hit數據: {merged_csv}")
    print(f"合併數據包含 {len(merged_data)} 行，{len(merged_data.columns)} 欄位")
    
    # 顯示統計信息
    print(f"\n=== 合併數據統計 ===")
    print(f"命中點數: {len(merged_data)}")
    print(f"平均匹配距離: {np.mean(merged_data['match_distance']):.2f}")
    print(f"最大匹配距離: {np.max(merged_data['match_distance']):.2f}")
    print(f"最小匹配距離: {np.min(merged_data['match_distance']):.2f}")
    
    return merged_data

def create_merged_all_data(pig_mapping_df, matches):
    """
    創建包含所有數據的合併文件（有配對和沒配對的）
    """
    print("\n=== 生成包含所有數據的合併文件 ===")
    
    # 首先生成merged_hit_data作為參考
    hit_data = create_merged_hit_data(pig_mapping_df, matches)
    
    # 獲取配對數據的索引
    hit_mask = matches["is_hit"]
    hit_pig_indices = np.where(hit_mask)[0]
    hit_pad_indices = matches["pad_index"][hit_mask]
    
    # 直接使用原始的pad_df和pig_df數據，避免數據缺失
    hit_pad_data = pad_df.iloc[hit_pad_indices].copy()
    hit_pig_data = pig_df.iloc[hit_pig_indices].copy()
    
    # 為PAD數據添加前綴
    pad_columns = {}
    for col in hit_pad_data.columns:
        if col in ['Filename', 'ROI_X', 'ROI_Y']:
            pad_columns[col] = f"PAD_{col}"
        else:
            pad_columns[col] = col
    
    hit_pad_data = hit_pad_data.rename(columns=pad_columns)
    
    # 為PIG數據添加前綴
    pig_columns = {}
    for col in hit_pig_data.columns:
        if col in ['Filename', 'ROI_X', 'ROI_Y']:
            pig_columns[col] = f"PIG_{col}"
        elif col in pad_df.columns:
            pig_columns[col] = f"PIG_{col}"
        else:
            pig_columns[col] = col
    
    hit_pig_data = hit_pig_data.rename(columns=pig_columns)
    
    # 合併配對的PAD和PIG數據
    paired_data = []
    for i in range(len(hit_pad_data)):
        row = {}
        # 添加PAD數據
        for col in hit_pad_data.columns:
            row[col] = hit_pad_data.iloc[i][col]
        # 添加PIG數據
        for col in hit_pig_data.columns:
            row[col] = hit_pig_data.iloc[i][col]
        paired_data.append(row)
    
    paired_df = pd.DataFrame(paired_data)
    
    # 創建未配對的PAD數據
    unpaired_pad_indices = set(range(len(pad_df))) - set(hit_pad_indices)
    unpaired_pad_data = pad_df.iloc[list(unpaired_pad_indices)].copy()
    
    # 為未配對的PAD數據添加前綴
    pad_columns_unpaired = {}
    for col in unpaired_pad_data.columns:
        if col in ['Filename', 'ROI_X', 'ROI_Y']:
            pad_columns_unpaired[col] = f"PAD_{col}"
        else:
            pad_columns_unpaired[col] = col
    
    unpaired_pad_data = unpaired_pad_data.rename(columns=pad_columns_unpaired)
    
    # 為未配對的PAD數據添加空的PIG欄位
    for col in paired_df.columns:
        if col not in unpaired_pad_data.columns:
            unpaired_pad_data[col] = "-"
    
    # 創建未配對的PIG數據
    unpaired_pig_indices = set(range(len(pig_df))) - set(hit_pig_indices)
    unpaired_pig_data = pig_df.iloc[list(unpaired_pig_indices)].copy()
    
    # 為未配對的PIG數據添加前綴
    pig_columns_unpaired = {}
    for col in unpaired_pig_data.columns:
        if col in ['Filename', 'ROI_X', 'ROI_Y']:
            pig_columns_unpaired[col] = f"PIG_{col}"
        elif col in pad_df.columns:
            pig_columns_unpaired[col] = f"PIG_{col}"
        else:
            pig_columns_unpaired[col] = col
    
    unpaired_pig_data = unpaired_pig_data.rename(columns=pig_columns_unpaired)
    
    # 為未配對的PIG數據添加空的PAD欄位
    for col in paired_df.columns:
        if col not in unpaired_pig_data.columns:
            unpaired_pig_data[col] = "-"
    
    # 合併所有數據
    all_merged_data = pd.concat([paired_df, unpaired_pad_data, unpaired_pig_data], ignore_index=True)
    
    # 重新排列欄位順序：與merged_hit_data.csv保持一致
    basic_info_cols = []
    ai_classification_cols = []
    
    for col in all_merged_data.columns:
        if col in ['PAD_Filename', 'PAD_ROI_X', 'PAD_ROI_Y', 'PIG_Filename', 'PIG_ROI_X', 'PIG_ROI_Y']:
            basic_info_cols.append(col)
        elif col in ['width', 'height', 'angle', 'PIG_width', 'PIG_height', 'PIG_angle']:
            basic_info_cols.append(col)
        else:
            ai_classification_cols.append(col)
    
    # 重新排列：基本資訊在前，AI分類在後
    new_columns = basic_info_cols + ai_classification_cols
    all_merged_data = all_merged_data[new_columns]
    
    # 添加匹配信息
    all_merged_data["match_distance"] = "-"
    all_merged_data["match_quality"] = "-"
    
    # 為配對的數據添加匹配信息
    for i in range(len(hit_pig_indices)):
        all_merged_data.iloc[i, all_merged_data.columns.get_loc("match_distance")] = matches["dist"][hit_mask][i]
        all_merged_data.iloc[i, all_merged_data.columns.get_loc("match_quality")] = "High" if matches["dist"][hit_mask][i] < thresh * 0.5 else "Medium"
    
    # 保存合併數據
    all_merged_csv = os.path.join(OUT_DIR, "merged_all_data.csv")
    all_merged_data.to_csv(all_merged_csv, index=False, encoding="utf-8-sig")
    
    print(f"[輸出] 包含所有數據的合併文件: {all_merged_csv}")
    print(f"總數據行數: {len(all_merged_data)}")
    print(f"配對數據: {len(paired_df)} 行")
    print(f"未配對PAD: {len(unpaired_pad_data)} 行")
    print(f"未配對PIG: {len(unpaired_pig_data)} 行")
    
    # 顯示統計信息
    print(f"\n=== 統計信息 ===")
    print(f"總PAD數據: {len(pad_df)}")
    print(f"總PIG數據: {len(pig_df)}")
    print(f"配對成功: {len(paired_df)}")
    print(f"未配對PAD: {len(unpaired_pad_data)}")
    print(f"未配對PIG: {len(unpaired_pig_data)}")
    
    return all_merged_data

def create_merged_union_data(pig_mapping_df, matches):
    """
    創建右側圖聯集數據，包含所有顯示在右側圖的點
    """
    print("\n=== 生成右側圖聯集數據 ===")
    
    # 獲取匹配信息
    hit_mask = matches["is_hit"]
    hit_pig_indices = np.where(hit_mask)[0]
    miss_pig_indices = np.where(~hit_mask)[0]
    hit_pad_indices = set(matches["pad_index"][hit_mask])
    all_pad_indices = set(range(len(PAD)))
    miss_pad_indices = list(all_pad_indices - hit_pad_indices)
    
    print(f"匹配的PIG點: {len(hit_pig_indices)}")
    print(f"未匹配的PIG點: {len(miss_pig_indices)}")
    print(f"未匹配的PAD點: {len(miss_pad_indices)}")
    
    # 收集所有右側圖的點數據
    union_data = []
    
    # 1. 綠色點：匹配的PIG點
    for i, pig_idx in enumerate(hit_pig_indices):
        pad_idx = matches["pad_index"][pig_idx]
        
        # 獲取PIG數據（使用對齊後的座標）
        pig_data = pig_df.iloc[pig_idx].copy()
        pad_data = pad_df.iloc[pad_idx].copy()
        
        # 創建合併行
        row = {}
        
        # 基本資訊（使用PAD座標系）
        row['Filename'] = pig_data['Filename']
        row['ROI_X'] = PIG_aligned[pig_idx, 0]  # 對齊後的PIG座標（PAD座標系）
        row['ROI_Y'] = PIG_aligned[pig_idx, 1]
        
        # PIG的size和AI分類數據
        for col in pig_data.index:
            if col not in ['Filename', 'ROI_X', 'ROI_Y']:
                row[col] = pig_data[col]
        
        # PAD的AI分類數據（重複欄位加前綴）
        for col in pad_data.index:
            if col not in ['Filename', 'ROI_X', 'ROI_Y']:
                if col in pig_data.index:
                    row[f'PAD_{col}'] = pad_data[col]
                else:
                    row[col] = pad_data[col]
        
        # 點狀態
        row['point_status'] = 'hit'
        
        union_data.append(row)
    
    # 2. 橘色點：未匹配的PIG點
    for pig_idx in miss_pig_indices:
        pig_data = pig_df.iloc[pig_idx].copy()
        
        # 創建行
        row = {}
        
        # 基本資訊（使用PAD座標系）
        row['Filename'] = pig_data['Filename']
        row['ROI_X'] = PIG_aligned[pig_idx, 0]  # 對齊後的PIG座標（PAD座標系）
        row['ROI_Y'] = PIG_aligned[pig_idx, 1]
        
        # PIG的size和AI分類數據
        for col in pig_data.index:
            if col not in ['Filename', 'ROI_X', 'ROI_Y']:
                row[col] = pig_data[col]
        
        # PAD相關欄位填"-"
        for col in pad_df.columns:
            if col not in ['Filename', 'ROI_X', 'ROI_Y']:
                if col in pig_df.columns:
                    row[f'PAD_{col}'] = "-"
                else:
                    row[col] = "-"
        
        # 點狀態
        row['point_status'] = 'Only PIG'
        
        union_data.append(row)
    
    # 3. 藍色點：未匹配的PAD點
    for pad_idx in miss_pad_indices:
        pad_data = pad_df.iloc[pad_idx].copy()
        
        # 創建行
        row = {}
        
        # 基本資訊（使用PAD座標系）
        row['Filename'] = pad_data['Filename']
        row['ROI_X'] = PAD[pad_idx, 0]  # PAD原始座標
        row['ROI_Y'] = PAD[pad_idx, 1]
        
        # PIG相關欄位填"-"
        for col in pig_df.columns:
            if col not in ['Filename', 'ROI_X', 'ROI_Y']:
                if col in pad_df.columns:
                    row[f'PIG_{col}'] = "-"
                else:
                    row[col] = "-"
        
        # PAD的size和AI分類數據
        for col in pad_data.index:
            if col not in ['Filename', 'ROI_X', 'ROI_Y']:
                if col in pig_df.columns:
                    row[f'PAD_{col}'] = pad_data[col]
                else:
                    row[col] = pad_data[col]
        
        # 點狀態
        row['point_status'] = 'Only PAD'
        
        union_data.append(row)
    
    # 轉換為DataFrame
    union_df = pd.DataFrame(union_data)
    
    # 重新排列欄位順序：基本資訊在前，AI分類在後，點狀態在最後
    basic_info_cols = ['Filename', 'ROI_X', 'ROI_Y']
    size_cols = ['width', 'height', 'angle']
    
    # 只包含實際存在的size欄位
    existing_size_cols = [col for col in size_cols if col in union_df.columns]
    ai_cols = [col for col in union_df.columns if col not in basic_info_cols + size_cols + ['point_status']]
    
    new_columns = basic_info_cols + existing_size_cols + ai_cols + ['point_status']
    union_df = union_df[new_columns]
    
    # 保存聯集數據
    union_csv = os.path.join(OUT_DIR, "merged_union.csv")
    union_df.to_csv(union_csv, index=False, encoding="utf-8-sig")
    
    print(f"[輸出] 右側圖聯集數據: {union_csv}")
    print(f"聯集數據包含 {len(union_df)} 行，{len(union_df.columns)} 欄位")
    
    # 顯示統計信息
    print(f"\n=== 聯集數據統計 ===")
    print(f"總點數: {len(union_df)}")
    print(f"匹配點 (hit): {len(union_df[union_df['point_status'] == 'hit'])}")
    print(f"僅PIG點 (Only PIG): {len(union_df[union_df['point_status'] == 'Only PIG'])}")
    print(f"僅PAD點 (Only PAD): {len(union_df[union_df['point_status'] == 'Only PAD'])}")
    
    return union_df

def toggle_flipx(event=None):
    global flip_x
    flip_x = not flip_x
    keep_pair_aligned_after_flip()
    refresh_selected_pig_marker()
    clear_match_layer()
    update_info()
    update_original_visibility()   # 新增：切換後也依規則顯示/隱藏
    fig.canvas.draw_idle()

def toggle_flipy(event=None):
    global flip_y
    flip_y = not flip_y
    keep_pair_aligned_after_flip()
    refresh_selected_pig_marker()
    clear_match_layer()
    update_info()
    update_original_visibility()   # 新增：切換後也依規則顯示/隱藏
    fig.canvas.draw_idle()

def update_original_visibility():
    """
    若已選完 PAD 與 PIG 一對點，且啟用 auto_hide_original_after_align，
    就把原始 PIG(藍點)隱藏；否則依 show_original 決定是否顯示。
    """
    if pad_pick is not None and pig_pick_idx is not None and auto_hide_original_after_align:
        sc_pig.set_visible(False)
    else:
        sc_pig.set_visible(show_original)

def axes_fit_points(ax, pts, margin=0.05, invert_y=False):
    """
    將座標軸縮放到能完整包含 pts，並預留 margin (%) 的邊界。
    """
    if pts is None or len(pts) == 0:
        return
    pts = np.asarray(pts)
    x0, x1 = np.min(pts[:, 0]), np.max(pts[:, 0])
    y0, y1 = np.min(pts[:, 1]), np.max(pts[:, 1])
    dx = max(x1 - x0, 1.0)
    dy = max(y1 - y0, 1.0)
    ax.set_xlim(x0 - dx * margin, x1 + dx * margin)
    if invert_y:
        # 注意倒 Y 軸
        ax.set_ylim(y1 + dy * margin, y0 - dy * margin)
    else:
        ax.set_ylim(y0 - dy * margin, y1 + dy * margin)


def ensure_point_visible(ax, pt, pad_ratio=0.08, invert_y=False):
    """
    若 pt 已經被選作對點，確保它不會被視窗裁掉。
    必要時將現有 xlim/ylim 向外擴一點(pad_ratio)。
    """
    if pt is None:
        return
    x, y = float(pt[0]), float(pt[1])
    xmin, xmax = ax.get_xlim()
    ymin, ymax = ax.get_ylim()
    w = max(xmax - xmin, 1.0)
    h = max(abs(ymax - ymin), 1.0)

    changed = False
    if x < xmin:
        xmin = x - w * pad_ratio; changed = True
    if x > xmax:
        xmax = x + w * pad_ratio; changed = True

    if not invert_y:
        if y < ymin:
            ymin = y - h * pad_ratio; changed = True
        if y > ymax:
            ymax = y + h * pad_ratio; changed = True
    else:
        # y 軸倒過來時要小心上下界
        ylo, yhi = min(ymin, ymax), max(ymin, ymax)
        if y < ylo:
            ylo = y - h * pad_ratio; changed = True
        if y > yhi:
            yhi = y + h * pad_ratio; changed = True
        # 回寫時保持倒置狀態
        if ymin > ymax:
            ymin, ymax = yhi, ylo
        else:
            ymin, ymax = ylo, yhi

    if changed:
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)

# 初始化
# ...完成 pig_pick_idx 指定與 offset 求解後：
recompute_aligned_cloud()
refresh_selected_pig_marker()
clear_match_layer()
update_info()


update_original_visibility()
fig.canvas.draw_idle()

# 綁定
cid = fig.canvas.mpl_connect("button_press_event", on_click)
cid_resize = fig.canvas.mpl_connect("resize_event", on_resize)
tb_thresh.on_submit(on_thresh_submit)
btn_match.on_clicked(do_match)
btn_reset.on_clicked(do_reset)
btn_save.on_clicked(do_save)
btn_flipx.on_clicked(toggle_flipx)
btn_flipy.on_clicked(toggle_flipy)
btn_toggle_orig.on_clicked(on_toggle_original)
btn_fit.on_clicked(do_fit_view)


plt.show()
