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
PAD_CSV  = os.path.join(DATA_DIR, "PAD.csv")
PIG_CSV  = os.path.join(DATA_DIR, "PIG.csv")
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
btn_fit     = Button(add_box(ax_ctrl, 0.26), "FIT VIEW", color='lightgray')

# 分隔線3
sep3 = ax_ctrl.axhline(y=0.49, xmin=0.1, xmax=0.9, color='gray', alpha=0.5, linewidth=0.8)

# 按鈕組 - 顯示控制
btn_toggle_orig = Button(add_box(ax_ctrl, 0.18), "SHOW/HIDE ORIG", color='lightcyan')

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
    base = apply_flip_x(PIG) if flip_x else PIG
    union = np.vstack([base, base + offset]) if len(base) else base
    axes_fit_points(ax_pig, union, margin=0.06, invert_y=INVERT_Y)
    if pig_pick_idx is not None:
        pt = PIG[pig_pick_idx:pig_pick_idx+1]
        if flip_x:
            pt = apply_flip_x(pt)
        pt = pt + offset
        ensure_point_visible(ax_pig, pt.ravel(), pad_ratio=0.08, invert_y=INVERT_Y)
    fig.canvas.draw_idle()

def pad_center_x():
    return float(np.mean(PAD[:,0]))

def apply_flip_x(points):
    """以 PAD 的 X 中心為鏡像軸水平翻轉 points（真正用於計算/顯示/輸出）"""
    cx = float(np.mean(PAD[:, 0]))
    out = points.copy()
    out[:, 0] = 2 * cx - out[:, 0]
    return out

def nearest_point(points, xy):
    d2 = np.sum((points - xy)**2, axis=1)
    idx = int(np.argmin(d2))
    return idx

def update_info():
    msg = f"offset = ({offset[0]:.1f}, {offset[1]:.1f}) | threshold = {thresh:.1f} | FlipX = {flip_x}"
    if matches is not None:
        hit = int((matches['dist'] <= thresh).sum())
        msg += f" | hit = {hit}/{len(PIG)}"
    info_text.set_text(msg)

def recompute_aligned_cloud():
    """更新 PIG 原始/對齊點雲；視窗僅依 PIG_aligned 調整，不理會原始藍點。"""
    global PIG_aligned

    # 1) 計算 base 與對齊點雲
    base = apply_flip_x(PIG) if flip_x else PIG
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
        if flip_x:
            pt = apply_flip_x(pt)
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
    pig_after = apply_flip_x(pig_orig) if flip_x else pig_orig
    offset[:] = pad_pick - pig_after.ravel()              # 讓 pig_after + offset == pad_pick
    recompute_aligned_cloud()

def clear_match_layer():
    sc_hits.set_offsets(np.empty((0,2)))
    sc_miss.set_offsets(np.empty((0,2)))

def refresh_selected_pig_marker():
    """右圖高亮當前選到的 PIG（以當前 flip / offset 轉成顯示座標之後標記）"""
    if pig_pick_idx is None:
        sel_pig_disp.set_offsets(np.empty((0, 2)))
        return
    pt = PIG[pig_pick_idx : pig_pick_idx + 1]
    if flip_x:
        pt = apply_flip_x(pt)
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
        disp = PIG
        if flip_x:
            disp = apply_flip_x(disp)
        disp = disp + offset
        idx = nearest_point(disp, xy)
        pig_pick_idx = idx

        # 讓這顆（套用 flip 後）對齊 PAD
        base = PIG[pig_pick_idx:pig_pick_idx+1]
        if flip_x:
            base = apply_flip_x(base)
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
    sc_hits.set_offsets(PIG_aligned[is_hit])
    sc_miss.set_offsets(PIG_aligned[~is_hit])
    matches = {"pad_index": idx, "dist": dist, "is_hit": is_hit}
    update_info(); fig.canvas.draw_idle()

def do_reset(event=None):
    global offset, flip_x, pad_pick, pig_pick_idx, matches
    offset[:] = 0.0
    flip_x = False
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
    base = apply_flip_x(PIG) if flip_x else PIG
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

def toggle_flipx(event=None):
    global flip_x
    flip_x = not flip_x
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
btn_toggle_orig.on_clicked(on_toggle_original)
btn_fit.on_clicked(do_fit_view)


plt.show()
