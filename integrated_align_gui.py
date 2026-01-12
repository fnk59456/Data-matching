# integrated_align_gui.py
# 整合 CSV 處理與 GUI 對位流程
# 左側 PAD，右側 PIG；以PIG為基準，支援 FlipX，Flip 後維持已選 PAD/PIG 對點重合；GridSpec 版面不遮住圖

import os
import tkinter as tk
from tkinter import filedialog, messagebox
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, TextBox
from matplotlib.gridspec import GridSpec
from scipy.spatial import cKDTree

# ======== 可調參數 ========
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "out_gui_align_split")

INVERT_Y = True      # 影像座標：Y 向下
DEFAULT_THRESH = 600.0     # 比對距離門檻
POINT_SIZE = 12        # 點大小
ALPHA = 0.9
show_original = True
auto_hide_original_after_align = True
# =========================

os.makedirs(OUT_DIR, exist_ok=True)

# ======== 資料夾選擇函數 ========
def select_folders():
    """讓使用者選擇 PAD 和 PIG 資料夾"""
    root = tk.Tk()
    root.withdraw()
    
    messagebox.showinfo("選擇資料夾", "請選擇 PAD 資料夾（包含 ai_data.csv, size_data.csv, roi_data.csv）")
    pad_folder = filedialog.askdirectory(title="選擇 PAD 資料夾")
    
    if not pad_folder:
        messagebox.showerror("錯誤", "未選擇 PAD 資料夾")
        return None, None
    
    messagebox.showinfo("選擇資料夾", "請選擇 PIG 資料夾（包含 ai_data.csv, size_data.csv, roi_data.csv）")
    pig_folder = filedialog.askdirectory(title="選擇 PIG 資料夾")
    
    if not pig_folder:
        messagebox.showerror("錯誤", "未選擇 PIG 資料夾")
        return None, None
    
    root.destroy()
    return pad_folder, pig_folder

# ======== CSV 處理函數（從 sc process_csv.py 移植）========
def process_folder_data(folder_path, suffix):
    """
    處理單一資料夾的 CSV 檔案
    讀取 ai_data.csv, size_data.csv, roi_data.csv
    回傳合併後的 DataFrame
    """
    print(f"\n處理 {suffix} 數據（資料夾：{folder_path}）...")
    
    # 構建文件路徑
    roi_file = os.path.join(folder_path, "roi_data.csv")
    ai_file = os.path.join(folder_path, "ai_data.csv")
    size_file = os.path.join(folder_path, "size_data.csv")
    
    # 檢查必要文件是否存在
    if not os.path.exists(roi_file):
        raise FileNotFoundError(f"找不到 {roi_file}")
    
    if not os.path.exists(ai_file):
        raise FileNotFoundError(f"找不到 {ai_file}")
    
    # 讀取ROI數據
    print(f"讀取 {roi_file}...")
    roi_df = pd.read_csv(roi_file)
    
    # 讀取AI數據
    print(f"讀取 {ai_file}...")
    ai_df = pd.read_csv(ai_file)
    
    # 讀取size數據（如果存在）
    size_df = None
    if os.path.exists(size_file):
        print(f"讀取 {size_file}...")
        size_df = pd.read_csv(size_file)
    else:
        print(f"注意：{size_file} 不存在，將跳過size相關欄位")
    
    # 定義標準化文件名的函數
    def normalize_filename(filename):
        """標準化文件名，去除.png後綴"""
        if pd.isna(filename):
            return filename
        filename_str = str(filename)
        if filename_str.endswith('.png'):
            return filename_str[:-4]  # 去除.png
        return filename_str
    
    # 處理ROI數據：提取Filename, ROI_X, ROI_Y
    roi_selected = roi_df[['Filename', 'ROI_X', 'ROI_Y']].copy()
    # 為ROI數據添加標準化的匹配鍵
    roi_selected['match_key'] = roi_selected['Filename'].apply(normalize_filename)
    
    # 處理AI數據：除了image_name以外的所有欄位
    ai_columns = [col for col in ai_df.columns if col != 'image_name']
    ai_selected = ai_df[ai_columns].copy()
    # 為AI數據添加標準化的匹配鍵
    ai_selected['match_key'] = ai_df['image_name'].apply(normalize_filename)
    
    # 處理size數據（如果存在）
    size_selected = None
    if size_df is not None:
        size_columns = ['width', 'height', 'angle']
        size_selected = size_df[['image_name'] + size_columns].copy()
        # 為size數據添加標準化的匹配鍵
        size_selected['match_key'] = size_selected['image_name'].apply(normalize_filename)
    
    # 合併數據
    print("合併數據...")
    
    # 首先合併ROI和AI數據，使用標準化的匹配鍵
    merged_df = pd.merge(
        roi_selected, 
        ai_selected, 
        on='match_key', 
        how='inner'
    )
    
    # 如果size數據存在，則合併size數據
    if size_selected is not None:
        merged_df = pd.merge(
            merged_df,
            size_selected,
            on='match_key',
            how='left',
            suffixes=('', '_size')
        )
        
        # 清理臨時欄位
        merged_df = merged_df.drop(['match_key', 'image_name_size'], axis=1, errors='ignore')
    else:
        # 如果沒有size數據，只清理match_key
        merged_df = merged_df.drop('match_key', axis=1, errors='ignore')
    
    # 重新排列欄位順序，將size相關欄位放在ai欄位之前
    columns = ['Filename', 'ROI_X', 'ROI_Y']
    if size_selected is not None:
        columns.extend(['width', 'height', 'angle'])
    columns.extend(ai_columns)
    
    # 確保所有欄位都存在
    available_columns = [col for col in columns if col in merged_df.columns]
    merged_df = merged_df[available_columns]
    
    print(f"合併後數據行數：{len(merged_df)}")
    print(f"欄位：{list(merged_df.columns)}")
    
    return merged_df

# ======== GUI 對位程式（從 gui_align_and_match_PIG based.py 移植）========
def run_alignment_gui(pad_df, pig_df):
    """
    執行 GUI 對位介面
    輸入：pad_df 和 pig_df（DataFrame）
    """
    # 檢查必要欄位
    if not {"ROI_X", "ROI_Y"}.issubset(pad_df.columns):
        raise ValueError("PAD 數據缺少 ROI_X, ROI_Y 欄位")
    if not {"ROI_X", "ROI_Y"}.issubset(pig_df.columns):
        raise ValueError("PIG 數據缺少 ROI_X, ROI_Y 欄位")
    
    PAD = pad_df[["ROI_X", "ROI_Y"]].to_numpy(float)
    PIG = pig_df[["ROI_X", "ROI_Y"]].to_numpy(float)
    
    # -------- 狀態 --------
    offset = np.array([0.0, 0.0])   # PAD 平移
    flip_x = False                  # 是否水平翻轉
    pig_pick = None                 # 已選的 PIG 座標
    pad_pick_idx = None             # 已選 PAD 的「原始索引」
    thresh = DEFAULT_THRESH
    matches = None                  # 比對結果
    PAD_aligned = PAD.copy()
    show_original_local = show_original  # 本地副本
    
    # ======== 版面：2 張圖 + 右側窄控制欄 ========
    plt.close("all")
    fig = plt.figure(figsize=(15, 10))
    gs = GridSpec(nrows=1, ncols=3, width_ratios=[1.0, 1.0, 0.25], figure=fig, 
                  left=0.05, right=0.98, top=0.88, bottom=0.12, wspace=0.02)
    
    ax_pad = fig.add_subplot(gs[0, 0])
    ax_pig = fig.add_subplot(gs[0, 1])
    ax_ctrl = fig.add_subplot(gs[0, 2])
    ax_ctrl.axis("off")
    
    # PAD 視圖
    ax_pad.set_title("PAD - Right click one PAD baseline point", fontsize=12, pad=8)
    ax_pad.set_xlabel("X", fontsize=11); ax_pad.set_ylabel("Y", fontsize=11)
    ax_pad.set_aspect("equal", adjustable="box")
    if INVERT_Y: ax_pad.invert_yaxis()
    sc_pad = ax_pad.scatter(PAD[:, 0], PAD[:, 1], s=POINT_SIZE, c="tab:red", alpha=ALPHA, label="PAD_original")
    sc_pad_aligned = ax_pad.scatter([], [], s=POINT_SIZE, c="purple", alpha=0.9, label="PAD_aligned")
    sc_hits = ax_pad.scatter([], [], s=POINT_SIZE+8, c="#00cc66", alpha=0.8, label="match (green)")
    sc_miss = ax_pad.scatter([], [], s=POINT_SIZE+8, c="#ff7f0e", alpha=0.8, label="PAD only (orange)")
    sel_pad_disp = ax_pad.scatter([], [], s=80, c="cyan", edgecolors="black", linewidths=1.0, zorder=5, label="selected PAD")
    sc_pig_on_pad = ax_pad.scatter([], [], s=POINT_SIZE, c="tab:blue", alpha=ALPHA, label="PIG only (blue)")
    ax_pad.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=10, frameon=True, fancybox=True, shadow=True)
    
    # PIG 視圖
    ax_pig.set_title("PIG - Left click one PIG baseline point", fontsize=12, pad=8)
    ax_pig.set_xlabel("X", fontsize=11); ax_pig.set_ylabel("Y", fontsize=11)
    ax_pig.set_aspect("equal", adjustable="box")
    if INVERT_Y: ax_pig.invert_yaxis()
    sc_pig = ax_pig.scatter(PIG[:, 0], PIG[:, 1], s=POINT_SIZE, c="tab:blue", alpha=ALPHA, label="PIG")
    sel_pig = ax_pig.scatter([], [], s=80, c="gold", edgecolors="black", linewidths=1.0, zorder=5, label="selected PIG")
    ax_pig.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=10, frameon=True, fancybox=True, shadow=True)
    
    # 右側控制面板
    def add_box(ax, y, h=0.05):
        return ax.inset_axes([0.05, y, 0.90, h])
    
    def add_textbox(ax, y, h=0.08):
        return ax.inset_axes([0.05, y, 0.90, h])
    
    tb_thresh = TextBox(add_textbox(ax_ctrl, 0.66), "", initial=str(DEFAULT_THRESH))
    thresh_label = ax_ctrl.text(0.5, 0.76, "Distance Threshold", ha='center', va='top', 
                                fontsize=9, fontweight='bold', transform=ax_ctrl.transAxes)
    
    btn_match = Button(add_box(ax_ctrl, 0.58), "MATCH", color='lightblue')
    btn_reset = Button(add_box(ax_ctrl, 0.50), "RESET", color='lightcoral')
    
    sep1 = ax_ctrl.axhline(y=0.67, xmin=0.1, xmax=0.9, color='gray', alpha=0.5, linewidth=0.8)
    
    btn_save = Button(add_box(ax_ctrl, 0.42), "CSV_OUTPUT", color='lightgreen')
    
    sep2 = ax_ctrl.axhline(y=0.61, xmin=0.1, xmax=0.9, color='gray', alpha=0.5, linewidth=0.8)
    
    btn_flipx = Button(add_box(ax_ctrl, 0.34), "HORIZONTAL FLIP", color='lightyellow')
    btn_fit = Button(add_box(ax_ctrl, 0.26), "FIT VIEW", color='lightgray')
    
    sep3 = ax_ctrl.axhline(y=0.49, xmin=0.1, xmax=0.9, color='gray', alpha=0.5, linewidth=0.8)
    
    btn_toggle_orig = Button(add_box(ax_ctrl, 0.18), "SHOW/HIDE ORIG", color='lightcyan')
    
    info_text = fig.text(0.5, 0.92, "", fontsize=11, ha='center', fontweight='bold', 
                        bbox=dict(boxstyle="round,pad=0.2", facecolor="lightblue", alpha=0.8))
    
    # ========= 幫手函式 =========
    def on_resize(event):
        if event is None:
            return
        fig.canvas.draw_idle()
    
    def do_fit_view(event=None):
        nonlocal offset, flip_x, pad_pick_idx
        base = apply_flip_x(PAD) if flip_x else PAD
        union = np.vstack([base, base + offset]) if len(base) else base
        axes_fit_points(ax_pad, union, margin=0.06, invert_y=INVERT_Y)
        axes_fit_points(ax_pig, PIG, margin=0.06, invert_y=INVERT_Y)
        if pad_pick_idx is not None:
            pt = PAD[pad_pick_idx:pad_pick_idx+1]
            if flip_x:
                pt = apply_flip_x(pt)
            pt = pt + offset
            ensure_point_visible(ax_pad, pt.ravel(), pad_ratio=0.08, invert_y=INVERT_Y)
        fig.canvas.draw_idle()
    
    def pig_center_x():
        return float(np.mean(PIG[:, 0]))
    
    def apply_flip_x(points):
        cx = float(np.mean(PIG[:, 0]))
        out = points.copy()
        out[:, 0] = 2 * cx - out[:, 0]
        return out
    
    def nearest_point(points, xy):
        d2 = np.sum((points - xy)**2, axis=1)
        idx = int(np.argmin(d2))
        return idx
    
    def update_info():
        nonlocal offset, thresh, flip_x, matches
        msg = f"offset = ({offset[0]:.1f}, {offset[1]:.1f}) | threshold = {thresh:.1f} | FlipX = {flip_x}"
        if matches is not None:
            hit = int((matches['dist'] <= thresh).sum())
            msg += f" | hit = {hit}/{len(PAD)}"
        info_text.set_text(msg)
    
    def recompute_aligned_cloud():
        nonlocal PAD_aligned, offset, flip_x, pad_pick_idx
        base = apply_flip_x(PAD) if flip_x else PAD
        PAD_aligned = base + offset
        
        sc_pad.set_offsets(base)
        sc_pad_aligned.set_offsets(PAD_aligned)
        update_original_visibility()
        
        if len(PAD_aligned):
            axes_fit_points(ax_pad, PAD_aligned, margin=0.06, invert_y=INVERT_Y)
        
        if pad_pick_idx is not None:
            pt = PAD[pad_pick_idx : pad_pick_idx + 1]
            if flip_x:
                pt = apply_flip_x(pt)
            pt = pt + offset
            ensure_point_visible(ax_pad, pt.ravel(), pad_ratio=0.08, invert_y=INVERT_Y)
        
        ax_pad.set_autoscale_on(False)
        ax_pad.set_xlim(ax_pad.get_xlim())
        ax_pad.set_ylim(ax_pad.get_ylim())
    
    def keep_pair_aligned_after_flip():
        nonlocal offset, flip_x, pig_pick, pad_pick_idx
        if pig_pick is None or pad_pick_idx is None:
            recompute_aligned_cloud()
            return
        pad_orig = PAD[pad_pick_idx : pad_pick_idx + 1]
        pad_after = apply_flip_x(pad_orig) if flip_x else pad_orig
        offset[:] = pig_pick - pad_after.ravel()
        recompute_aligned_cloud()
    
    def clear_match_layer():
        sc_hits.set_offsets(np.empty((0, 2)))
        sc_miss.set_offsets(np.empty((0, 2)))
        sc_pig_on_pad.set_offsets(np.empty((0, 2)))
    
    def refresh_selected_pad_marker():
        nonlocal pad_pick_idx, flip_x, offset
        if pad_pick_idx is None:
            sel_pad_disp.set_offsets(np.empty((0, 2)))
            return
        pt = PAD[pad_pick_idx : pad_pick_idx + 1]
        if flip_x:
            pt = apply_flip_x(pt)
        pt = pt + offset
        sel_pad_disp.set_offsets(pt)
    
    # ========= 事件 =========
    def on_click(event):
        nonlocal pig_pick, pad_pick_idx, offset, flip_x
        if event.inaxes is None or event.button != 1:
            return
        xy = np.array([event.xdata, event.ydata], float)
        if xy[0] is None or xy[1] is None:
            return
        
        if event.inaxes == ax_pig:
            idx = nearest_point(PIG, xy)
            pig_pick = PIG[idx].copy()
            sel_pig.set_offsets([pig_pick])
            update_info(); fig.canvas.draw_idle()
        elif event.inaxes == ax_pad:
            if pig_pick is None:
                return
            disp = PAD
            if flip_x:
                disp = apply_flip_x(disp)
            disp = disp + offset
            idx = nearest_point(disp, xy)
            pad_pick_idx = idx
            
            base = PAD[pad_pick_idx:pad_pick_idx+1]
            if flip_x:
                base = apply_flip_x(base)
            offset[:] = pig_pick - base.ravel()
            
            recompute_aligned_cloud()
            refresh_selected_pad_marker()
            clear_match_layer()
            update_info(); fig.canvas.draw_idle()
    
    def on_thresh_submit(text):
        nonlocal thresh
        try:
            v = float(text)
            if v <= 0: raise ValueError
            thresh = v
        except Exception:
            thresh = DEFAULT_THRESH
            tb_thresh.set_val(str(DEFAULT_THRESH))
        update_info(); fig.canvas.draw_idle()
    
    def do_match(event=None):
        nonlocal matches
        tree = cKDTree(PIG)
        dist, idx = tree.query(PAD_aligned, k=1)
        is_hit = dist <= thresh
        
        matches = {"pig_index": idx, "dist": dist, "is_hit": is_hit}
        
        hit_pig_points = PIG[matches["pig_index"][is_hit]]
        sc_hits.set_offsets(hit_pig_points)
        
        miss_pad_points = PAD_aligned[~is_hit]
        sc_miss.set_offsets(miss_pad_points)
        
        hit_pig_indices = set(matches["pig_index"][is_hit])
        all_pig_indices = set(range(len(PIG)))
        miss_pig_indices = list(all_pig_indices - hit_pig_indices)
        miss_pig_points = PIG[miss_pig_indices]
        sc_pig_on_pad.set_offsets(miss_pig_points)
        
        update_info(); fig.canvas.draw_idle()
    
    def do_reset(event=None):
        nonlocal offset, flip_x, pig_pick, pad_pick_idx, matches
        offset[:] = 0.0
        flip_x = False
        pig_pick = None
        pad_pick_idx = None
        matches = None
        sel_pig.set_offsets(np.empty((0, 2)))
        sel_pad_disp.set_offsets(np.empty((0, 2)))
        recompute_aligned_cloud()
        clear_match_layer()
        update_info(); fig.canvas.draw_idle()
    
    def on_toggle_original(event=None):
        nonlocal show_original_local
        vis = not sc_pad.get_visible()
        sc_pad.set_visible(vis)
        show_original_local = vis
        fig.canvas.draw_idle()
    
    def do_save(event=None):
        nonlocal matches, flip_x
        if matches is None:
            print("尚未比對（請先 MATCH）")
            return
        out = pad_df.copy()
        base = apply_flip_x(PAD) if flip_x else PAD
        out["PAD_X"] = PAD[:, 0]
        out["PAD_Y"] = PAD[:, 1]
        out["PAD_X_flip"] = base[:, 0]
        out["PAD_Y_flip"] = base[:, 1]
        out["PAD_X_aligned"] = PAD_aligned[:, 0]
        out["PAD_Y_aligned"] = PAD_aligned[:, 1]
        out["nearest_PIG_index"] = matches["pig_index"]
        out["nearest_PIG_X"] = PIG[matches["pig_index"], 0]
        out["nearest_PIG_Y"] = PIG[matches["pig_index"], 1]
        out["distance"] = matches["dist"]
        out["is_hit"] = matches["is_hit"].astype(int)
        out_csv = os.path.join(OUT_DIR, "PAD_to_PIG_gui_mapping_split.csv")
        out.to_csv(out_csv, index=False, encoding="utf-8-sig")
        print(f"[輸出] {out_csv}")
        
        create_merged_hit_data(out, matches)
        create_merged_all_data(out, matches)
        create_merged_union_data(out, matches)
    
    def create_merged_hit_data(pad_mapping_df, matches):
        print("\n=== 生成合併的hit數據 ===")
        
        hit_mask = matches["is_hit"]
        hit_pad_indices = np.where(hit_mask)[0]
        hit_pig_indices = matches["pig_index"][hit_mask]
        
        print(f"命中點數量: {len(hit_pad_indices)}")
        
        if len(hit_pad_indices) == 0:
            print("沒有命中點，無法生成合併數據")
            return
        
        hit_pad_data = pad_df.iloc[hit_pad_indices].copy()
        hit_pig_data = pig_df.iloc[hit_pig_indices].copy()
        
        hit_pad_data = hit_pad_data.reset_index(drop=True)
        hit_pig_data = hit_pig_data.reset_index(drop=True)
        
        pad_columns = {}
        for col in hit_pad_data.columns:
            if col in ['Filename', 'ROI_X', 'ROI_Y']:
                pad_columns[col] = f"PAD_{col}"
            else:
                pad_columns[col] = col
        
        hit_pad_data = hit_pad_data.rename(columns=pad_columns)
        
        pig_columns = {}
        for col in hit_pig_data.columns:
            if col in ['Filename', 'ROI_X', 'ROI_Y']:
                pig_columns[col] = f"PIG_{col}"
            else:
                if col in hit_pad_data.columns:
                    pig_columns[col] = f"PIG_{col}"
                else:
                    pig_columns[col] = col
        
        hit_pig_data = hit_pig_data.rename(columns=pig_columns)
        
        merged_data = pd.concat([hit_pad_data, hit_pig_data], axis=1)
        
        all_columns = list(merged_data.columns)
        basic_info_cols = []
        ai_classification_cols = []
        
        for col in all_columns:
            if col in ['PAD_Filename', 'PAD_ROI_X', 'PAD_ROI_Y', 'PIG_Filename', 'PIG_ROI_X', 'PIG_ROI_Y']:
                basic_info_cols.append(col)
            elif col in ['width', 'height', 'angle', 'PIG_width', 'PIG_height', 'PIG_angle']:
                basic_info_cols.append(col)
            else:
                ai_classification_cols.append(col)
        
        new_columns = basic_info_cols + ai_classification_cols
        merged_data = merged_data[new_columns]
        
        merged_data["match_distance"] = matches["dist"][hit_mask]
        merged_data["match_quality"] = "High" if np.mean(matches["dist"][hit_mask]) < thresh * 0.5 else "Medium"
        
        merged_csv = os.path.join(OUT_DIR, "merged_hit_data.csv")
        merged_data.to_csv(merged_csv, index=False, encoding="utf-8-sig")
        
        print(f"[輸出] 合併的hit數據: {merged_csv}")
        print(f"合併數據包含 {len(merged_data)} 行，{len(merged_data.columns)} 欄位")
        
        print(f"\n=== 合併數據統計 ===")
        print(f"命中點數: {len(merged_data)}")
        print(f"平均匹配距離: {np.mean(merged_data['match_distance']):.2f}")
        print(f"最大匹配距離: {np.max(merged_data['match_distance']):.2f}")
        print(f"最小匹配距離: {np.min(merged_data['match_distance']):.2f}")
        
        return merged_data
    
    def create_merged_all_data(pad_mapping_df, matches):
        print("\n=== 生成包含所有數據的合併文件 ===")
        
        create_merged_hit_data(pad_mapping_df, matches)
        
        hit_mask = matches["is_hit"]
        hit_pad_indices = np.where(hit_mask)[0]
        hit_pig_indices = matches["pig_index"][hit_mask]
        
        hit_pad_data = pad_df.iloc[hit_pad_indices].copy()
        hit_pig_data = pig_df.iloc[hit_pig_indices].copy()
        
        pad_columns = {}
        for col in hit_pad_data.columns:
            if col in ['Filename', 'ROI_X', 'ROI_Y']:
                pad_columns[col] = f"PAD_{col}"
            else:
                pad_columns[col] = col
        
        hit_pad_data = hit_pad_data.rename(columns=pad_columns)
        
        pig_columns = {}
        for col in hit_pig_data.columns:
            if col in ['Filename', 'ROI_X', 'ROI_Y']:
                pig_columns[col] = f"PIG_{col}"
            elif col in pad_df.columns:
                pig_columns[col] = f"PIG_{col}"
            else:
                pig_columns[col] = col
        
        hit_pig_data = hit_pig_data.rename(columns=pig_columns)
        
        paired_data = []
        for i in range(len(hit_pad_data)):
            row = {}
            for col in hit_pad_data.columns:
                row[col] = hit_pad_data.iloc[i][col]
            for col in hit_pig_data.columns:
                row[col] = hit_pig_data.iloc[i][col]
            paired_data.append(row)
        
        paired_df = pd.DataFrame(paired_data)
        
        unpaired_pad_indices = set(range(len(pad_df))) - set(hit_pad_indices)
        unpaired_pad_data = pad_df.iloc[list(unpaired_pad_indices)].copy()
        
        pad_columns_unpaired = {}
        for col in unpaired_pad_data.columns:
            if col in ['Filename', 'ROI_X', 'ROI_Y']:
                pad_columns_unpaired[col] = f"PAD_{col}"
            else:
                pad_columns_unpaired[col] = col
        
        unpaired_pad_data = unpaired_pad_data.rename(columns=pad_columns_unpaired)
        
        for col in paired_df.columns:
            if col not in unpaired_pad_data.columns:
                unpaired_pad_data[col] = "-"
        
        unpaired_pig_indices = set(range(len(pig_df))) - set(hit_pig_indices)
        unpaired_pig_data = pig_df.iloc[list(unpaired_pig_indices)].copy()
        
        pig_columns_unpaired = {}
        for col in unpaired_pig_data.columns:
            if col in ['Filename', 'ROI_X', 'ROI_Y']:
                pig_columns_unpaired[col] = f"PIG_{col}"
            elif col in pad_df.columns:
                pig_columns_unpaired[col] = f"PIG_{col}"
            else:
                pig_columns_unpaired[col] = col
        
        unpaired_pig_data = unpaired_pig_data.rename(columns=pig_columns_unpaired)
        
        for col in paired_df.columns:
            if col not in unpaired_pig_data.columns:
                unpaired_pig_data[col] = "-"
        
        all_merged_data = pd.concat([paired_df, unpaired_pad_data, unpaired_pig_data], ignore_index=True)
        
        basic_info_cols = []
        ai_classification_cols = []
        
        for col in all_merged_data.columns:
            if col in ['PAD_Filename', 'PAD_ROI_X', 'PAD_ROI_Y', 'PIG_Filename', 'PIG_ROI_X', 'PIG_ROI_Y']:
                basic_info_cols.append(col)
            elif col in ['width', 'height', 'angle', 'PIG_width', 'PIG_height', 'PIG_angle']:
                basic_info_cols.append(col)
            else:
                ai_classification_cols.append(col)
        
        new_columns = basic_info_cols + ai_classification_cols
        all_merged_data = all_merged_data[new_columns]
        
        all_merged_data["match_distance"] = "-"
        all_merged_data["match_quality"] = "-"
        
        for i in range(len(hit_pad_indices)):
            all_merged_data.iloc[i, all_merged_data.columns.get_loc("match_distance")] = matches["dist"][hit_mask][i]
            all_merged_data.iloc[i, all_merged_data.columns.get_loc("match_quality")] = "High" if matches["dist"][hit_mask][i] < thresh * 0.5 else "Medium"
        
        all_merged_csv = os.path.join(OUT_DIR, "merged_all_data.csv")
        all_merged_data.to_csv(all_merged_csv, index=False, encoding="utf-8-sig")
        
        print(f"[輸出] 包含所有數據的合併文件: {all_merged_csv}")
        print(f"總數據行數: {len(all_merged_data)}")
        print(f"配對數據: {len(paired_df)} 行")
        print(f"未配對PAD: {len(unpaired_pad_data)} 行")
        print(f"未配對PIG: {len(unpaired_pig_data)} 行")
        
        print(f"\n=== 統計信息 ===")
        print(f"總PAD數據: {len(pad_df)}")
        print(f"總PIG數據: {len(pig_df)}")
        print(f"配對成功: {len(paired_df)}")
        print(f"未配對PAD: {len(unpaired_pad_data)}")
        print(f"未配對PIG: {len(unpaired_pig_data)}")
        
        return all_merged_data
    
    def create_merged_union_data(pad_mapping_df, matches):
        print("\n=== 生成左側圖聯集數據 ===")
        
        hit_mask = matches["is_hit"]
        hit_pad_indices = np.where(hit_mask)[0]
        miss_pad_indices = np.where(~hit_mask)[0]
        hit_pig_indices = set(matches["pig_index"][hit_mask])
        all_pig_indices = set(range(len(PIG)))
        miss_pig_indices = list(all_pig_indices - hit_pig_indices)
        
        print(f"匹配的PAD點: {len(hit_pad_indices)}")
        print(f"未匹配的PAD點: {len(miss_pad_indices)}")
        print(f"未匹配的PIG點: {len(miss_pig_indices)}")
        
        union_data = []
        
        for i, pad_idx in enumerate(hit_pad_indices):
            pig_idx = matches["pig_index"][pad_idx]
            
            pad_data = pad_df.iloc[pad_idx].copy()
            pig_data = pig_df.iloc[pig_idx].copy()
            
            row = {}
            
            row['Filename'] = pad_data['Filename']
            row['ROI_X'] = PIG[pig_idx, 0]
            row['ROI_Y'] = PIG[pig_idx, 1]
            
            for col in pad_data.index:
                if col not in ['Filename', 'ROI_X', 'ROI_Y']:
                    row[col] = pad_data[col]
            
            for col in pig_data.index:
                if col not in ['Filename', 'ROI_X', 'ROI_Y']:
                    if col in pad_data.index:
                        row[f'PIG_{col}'] = pig_data[col]
                    else:
                        row[col] = pig_data[col]
            
            row['point_status'] = 'hit'
            
            union_data.append(row)
        
        for pad_idx in miss_pad_indices:
            pad_data = pad_df.iloc[pad_idx].copy()
            
            row = {}
            
            row['Filename'] = pad_data['Filename']
            row['ROI_X'] = PAD_aligned[pad_idx, 0]
            row['ROI_Y'] = PAD_aligned[pad_idx, 1]
            
            for col in pad_data.index:
                if col not in ['Filename', 'ROI_X', 'ROI_Y']:
                    row[col] = pad_data[col]
            
            for col in pig_df.columns:
                if col not in ['Filename', 'ROI_X', 'ROI_Y']:
                    if col in pad_df.columns:
                        row[f'PIG_{col}'] = "-"
                    else:
                        row[col] = "-"
            
            row['point_status'] = 'Only PAD'
            
            union_data.append(row)
        
        for pig_idx in miss_pig_indices:
            pig_data = pig_df.iloc[pig_idx].copy()
            
            row = {}
            
            row['Filename'] = pig_data['Filename']
            row['ROI_X'] = PIG[pig_idx, 0]
            row['ROI_Y'] = PIG[pig_idx, 1]
            
            for col in pad_df.columns:
                if col not in ['Filename', 'ROI_X', 'ROI_Y']:
                    row[col] = "-"
            
            for col in pig_data.index:
                if col not in ['Filename', 'ROI_X', 'ROI_Y']:
                    if col in pad_df.columns:
                        row[f'PIG_{col}'] = pig_data[col]
                    else:
                        row[col] = pig_data[col]
            
            row['point_status'] = 'Only PIG'
            
            union_data.append(row)
        
        union_df = pd.DataFrame(union_data)
        
        basic_info_cols = ['Filename', 'ROI_X', 'ROI_Y']
        size_cols = ['width', 'height', 'angle']
        ai_cols = [col for col in union_df.columns if col not in basic_info_cols + size_cols + ['point_status']]
        
        new_columns = basic_info_cols + size_cols + ai_cols + ['point_status']
        union_df = union_df[new_columns]
        
        union_csv = os.path.join(OUT_DIR, "merged_union.csv")
        union_df.to_csv(union_csv, index=False, encoding="utf-8-sig")
        
        print(f"[輸出] 左側圖聯集數據: {union_csv}")
        print(f"聯集數據包含 {len(union_df)} 行，{len(union_df.columns)} 欄位")
        
        print(f"\n=== 聯集數據統計 ===")
        print(f"總點數: {len(union_df)}")
        print(f"匹配點 (hit): {len(union_df[union_df['point_status'] == 'hit'])}")
        print(f"僅PAD點 (Only PAD): {len(union_df[union_df['point_status'] == 'Only PAD'])}")
        print(f"僅PIG點 (Only PIG): {len(union_df[union_df['point_status'] == 'Only PIG'])}")
        
        return union_df
    
    def toggle_flipx(event=None):
        nonlocal flip_x
        flip_x = not flip_x
        keep_pair_aligned_after_flip()
        refresh_selected_pad_marker()
        clear_match_layer()
        update_info()
        update_original_visibility()
        fig.canvas.draw_idle()
    
    def update_original_visibility():
        nonlocal pig_pick, pad_pick_idx, show_original_local
        if pig_pick is not None and pad_pick_idx is not None and auto_hide_original_after_align:
            sc_pad.set_visible(False)
        else:
            sc_pad.set_visible(show_original_local)
    
    def axes_fit_points(ax, pts, margin=0.05, invert_y=False):
        if pts is None or len(pts) == 0:
            return
        pts = np.asarray(pts)
        x0, x1 = np.min(pts[:, 0]), np.max(pts[:, 0])
        y0, y1 = np.min(pts[:, 1]), np.max(pts[:, 1])
        dx = max(x1 - x0, 1.0)
        dy = max(y1 - y0, 1.0)
        ax.set_xlim(x0 - dx * margin, x1 + dx * margin)
        if invert_y:
            ax.set_ylim(y1 + dy * margin, y0 - dy * margin)
        else:
            ax.set_ylim(y0 - dy * margin, y1 + dy * margin)
    
    def ensure_point_visible(ax, pt, pad_ratio=0.08, invert_y=False):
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
            ylo, yhi = min(ymin, ymax), max(ymin, ymax)
            if y < ylo:
                ylo = y - h * pad_ratio; changed = True
            if y > yhi:
                yhi = y + h * pad_ratio; changed = True
            if ymin > ymax:
                ymin, ymax = yhi, ylo
            else:
                ymin, ymax = ylo, yhi
        
        if changed:
            ax.set_xlim(xmin, xmax)
            ax.set_ylim(ymin, ymax)
    
    # 初始化
    recompute_aligned_cloud()
    refresh_selected_pad_marker()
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
    btn_toggle_orig.on_clicked(on_toggle_original)
    btn_fit.on_clicked(do_fit_view)
    
    plt.show()

# ======== 主程式 ========
def main():
    print("=" * 50)
    print("整合 CSV 處理與 GUI 對位流程")
    print("=" * 50)
    
    # 選擇資料夾
    pad_folder, pig_folder = select_folders()
    
    if pad_folder is None or pig_folder is None:
        print("未選擇資料夾，程式結束")
        return
    
    print(f"\nPAD 資料夾: {pad_folder}")
    print(f"PIG 資料夾: {pig_folder}")
    
    try:
        # 處理 CSV
        pad_df = process_folder_data(pad_folder, 'PAD')
        pig_df = process_folder_data(pig_folder, 'PIG')
        
        print("\n" + "=" * 50)
        print("CSV 處理完成，啟動 GUI 對位介面...")
        print("=" * 50)
        
        # 啟動 GUI
        run_alignment_gui(pad_df, pig_df)
        
    except Exception as e:
        print(f"\n錯誤：{str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
