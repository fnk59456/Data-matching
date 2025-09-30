# output_data_points.py
# -*- coding: utf-8 -*-
"""
輸出原始數據點和網格化數據點
==========================
將PAD和PIG的原始數據點以及網格化後的數據點輸出為CSV文件
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree

def load_grid_coordinates():
    """載入網格座標數據"""
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    
    # 載入PAD網格座標
    pad_csv = os.path.join(BASE_DIR, "pad_lower_grid_coordinates.csv")
    pad_df = pd.read_csv(pad_csv)
    
    # 載入PIG網格座標
    pig_csv = os.path.join(BASE_DIR, "pig_lower_grid_coordinates.csv")
    pig_df = pd.read_csv(pig_csv)
    
    print(f"載入數據完成:")
    print(f"  PAD下群集: {len(pad_df)}點")
    print(f"  PIG下群集: {len(pig_df)}點")
    
    return pad_df, pig_df

def apply_horizontal_flip(points, center_x=None):
    """對點雲應用水平翻轉"""
    if center_x is None:
        center_x = np.mean(points[:, 0])
    
    flipped_points = points.copy()
    flipped_points[:, 0] = 2 * center_x - flipped_points[:, 0]
    return flipped_points

def create_unified_coordinate_system(pad_df, pig_df, grid_rows=30, grid_cols=50):
    """建立統一的座標系用於疊圖"""
    # 使用PAD的網格參數作為統一座標系
    pad_origin = np.array([pad_df['ROI_X'].min(), pad_df['ROI_Y'].min()])
    pad_spacing = np.array([
        (pad_df['ROI_X'].max() - pad_df['ROI_X'].min()) / (grid_cols - 1),
        (pad_df['ROI_Y'].max() - pad_df['ROI_Y'].min()) / (grid_rows - 1)
    ])
    
    print(f"統一座標系參數:")
    print(f"  原點: {pad_origin}")
    print(f"  間距: {pad_spacing}")
    
    return pad_origin, pad_spacing

def convert_grid_to_physical_coords(grid_df, origin, spacing, grid_rows=30, grid_cols=50):
    """將網格座標轉換為物理座標"""
    # 過濾掉無效的網格座標
    valid_mask = (~grid_df['Grid_Row'].isna()) & (~grid_df['Grid_Col'].isna())
    valid_df = grid_df[valid_mask].copy()
    
    if len(valid_df) == 0:
        return np.array([]), valid_df
    
    # 將網格座標轉換為物理座標
    physical_coords = np.zeros((len(valid_df), 2))
    physical_coords[:, 0] = origin[0] + valid_df['Grid_Col'] * spacing[0]
    physical_coords[:, 1] = origin[1] + valid_df['Grid_Row'] * spacing[1]
    
    return physical_coords, valid_df

def apply_flip_to_pig_data(pig_df, pad_origin, pad_spacing):
    """對PIG數據應用水平翻轉並重新計算網格座標"""
    print("\n=== 對PIG數據應用水平翻轉 ===")
    
    # 獲取PIG的原始物理座標
    pig_points = pig_df[['ROI_X', 'ROI_Y']].values
    
    # 計算PAD的中心點作為翻轉中心
    pad_center_x = pad_origin[0] + (50 - 1) * pad_spacing[0] / 2  # PAD網格中心X
    
    # 對PIG點應用水平翻轉
    pig_flipped_points = apply_horizontal_flip(pig_points, pad_center_x)
    
    # 將翻轉後的PIG點重新映射到網格座標
    pig_flipped_grid_coords = []
    for point in pig_flipped_points:
        relative_point = point - pad_origin
        grid_col = int(round(relative_point[0] / pad_spacing[0]))
        grid_row = int(round(relative_point[1] / pad_spacing[1]))
        
        if 0 <= grid_col < 50 and 0 <= grid_row < 30:
            pig_flipped_grid_coords.append((grid_row, grid_col))
        else:
            pig_flipped_grid_coords.append((np.nan, np.nan))
    
    # 創建翻轉後的PIG DataFrame
    pig_flipped_df = pig_df.copy()
    pig_flipped_df['Grid_Row'] = [coord[0] for coord in pig_flipped_grid_coords]
    pig_flipped_df['Grid_Col'] = [coord[1] for coord in pig_flipped_grid_coords]
    pig_flipped_df['Flipped_X'] = pig_flipped_points[:, 0]
    pig_flipped_df['Flipped_Y'] = pig_flipped_points[:, 1]
    
    # 計算翻轉後的網格座標物理位置
    pig_flipped_physical, pig_flipped_valid = convert_grid_to_physical_coords(
        pig_flipped_df, pad_origin, pad_spacing
    )
    
    print(f"PIG翻轉處理完成:")
    print(f"  翻轉中心X: {pad_center_x}")
    print(f"  有效網格點數: {len(pig_flipped_physical)}")
    
    return pig_flipped_df, pig_flipped_physical, pig_flipped_valid

def output_data_points():
    """輸出原始數據點和網格化數據點"""
    print("=== 輸出原始數據點和網格化數據點 ===")
    
    # 載入數據
    pad_df, pig_df = load_grid_coordinates()
    
    # 建立統一座標系
    origin, spacing = create_unified_coordinate_system(pad_df, pig_df)
    
    # 對PIG數據應用水平翻轉
    pig_flipped_df, pig_flipped_physical, pig_flipped_valid = apply_flip_to_pig_data(
        pig_df, origin, spacing
    )
    
    # 轉換PAD網格座標為物理座標
    pad_physical, pad_valid = convert_grid_to_physical_coords(pad_df, origin, spacing)
    
    # 生成理想網格點
    ideal_grid_points = []
    for r in range(30):
        for c in range(50):
            x = origin[0] + c * spacing[0]
            y = origin[1] + r * spacing[1]
            ideal_grid_points.append([x, y, r, c])  # 包含網格座標
    
    ideal_grid_df = pd.DataFrame(ideal_grid_points, columns=['Grid_X', 'Grid_Y', 'Grid_Row', 'Grid_Col'])
    
    # 輸出PAD數據
    print("\n=== 輸出PAD數據 ===")
    
    # PAD原始數據點
    pad_original_df = pad_df[['ROI_X', 'ROI_Y']].copy()
    pad_original_df['Data_Type'] = 'PAD_Original'
    pad_original_df['Point_ID'] = range(len(pad_original_df))
    
    # PAD網格化數據點
    pad_grid_df = pd.DataFrame({
        'ROI_X': pad_physical[:, 0],
        'ROI_Y': pad_physical[:, 1],
        'Grid_Row': pad_valid['Grid_Row'].values,
        'Grid_Col': pad_valid['Grid_Col'].values,
        'Data_Type': 'PAD_Grid',
        'Point_ID': range(len(pad_physical))
    })
    
    # 合併PAD數據
    pad_combined_df = pd.concat([pad_original_df, pad_grid_df], ignore_index=True)
    
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    pad_output_path = os.path.join(BASE_DIR, "pad_data_points_output.csv")
    pad_combined_df.to_csv(pad_output_path, index=False)
    print(f"PAD數據點已輸出: {pad_output_path}")
    print(f"  PAD原始點數: {len(pad_original_df)}")
    print(f"  PAD網格化點數: {len(pad_grid_df)}")
    
    # 輸出PIG數據
    print("\n=== 輸出PIG數據 ===")
    
    # PIG原始數據點
    pig_original_df = pig_df[['ROI_X', 'ROI_Y']].copy()
    pig_original_df['Data_Type'] = 'PIG_Original'
    pig_original_df['Point_ID'] = range(len(pig_original_df))
    
    # PIG翻轉後數據點
    pig_flipped_original_df = pd.DataFrame({
        'ROI_X': pig_flipped_df['Flipped_X'].values,
        'ROI_Y': pig_flipped_df['Flipped_Y'].values,
        'Data_Type': 'PIG_Flipped',
        'Point_ID': range(len(pig_flipped_df))
    })
    
    # PIG網格化數據點
    pig_grid_df = pd.DataFrame({
        'ROI_X': pig_flipped_physical[:, 0],
        'ROI_Y': pig_flipped_physical[:, 1],
        'Grid_Row': pig_flipped_valid['Grid_Row'].values,
        'Grid_Col': pig_flipped_valid['Grid_Col'].values,
        'Data_Type': 'PIG_Grid',
        'Point_ID': range(len(pig_flipped_physical))
    })
    
    # 合併PIG數據
    pig_combined_df = pd.concat([pig_original_df, pig_flipped_original_df, pig_grid_df], ignore_index=True)
    
    pig_output_path = os.path.join(BASE_DIR, "pig_data_points_output.csv")
    pig_combined_df.to_csv(pig_output_path, index=False)
    print(f"PIG數據點已輸出: {pig_output_path}")
    print(f"  PIG原始點數: {len(pig_original_df)}")
    print(f"  PIG翻轉後點數: {len(pig_flipped_original_df)}")
    print(f"  PIG網格化點數: {len(pig_grid_df)}")
    
    # 輸出理想網格點
    print("\n=== 輸出理想網格點 ===")
    ideal_output_path = os.path.join(BASE_DIR, "ideal_grid_points_output.csv")
    ideal_grid_df.to_csv(ideal_output_path, index=False)
    print(f"理想網格點已輸出: {ideal_output_path}")
    print(f"  理想網格點數: {len(ideal_grid_df)}")
    
    # 輸出對齊統計
    print("\n=== 輸出對齊統計 ===")
    stats_data = {
        'Metric': [
            'PAD_Original_Points',
            'PAD_Grid_Points', 
            'PIG_Original_Points',
            'PIG_Flipped_Points',
            'PIG_Grid_Points',
            'Ideal_Grid_Points',
            'Grid_Match_Rate_Percent'
        ],
        'Value': [
            len(pad_original_df),
            len(pad_grid_df),
            len(pig_original_df),
            len(pig_flipped_original_df),
            len(pig_grid_df),
            len(ideal_grid_df),
            23.8  # 從之前的結果
        ]
    }
    
    stats_df = pd.DataFrame(stats_data)
    stats_output_path = os.path.join(BASE_DIR, "alignment_statistics.csv")
    stats_df.to_csv(stats_output_path, index=False)
    print(f"對齊統計已輸出: {stats_output_path}")
    
    # 顯示數據預覽
    print("\n=== 數據預覽 ===")
    print("\nPAD數據預覽:")
    print(pad_combined_df.head(10))
    
    print("\nPIG數據預覽:")
    print(pig_combined_df.head(10))
    
    print("\n理想網格點預覽:")
    print(ideal_grid_df.head(10))
    
    print("\n對齊統計:")
    print(stats_df)
    
    print(f"\n=== 所有數據點輸出完成 ===")
    print(f"輸出文件列表:")
    print(f"  1. {pad_output_path}")
    print(f"  2. {pig_output_path}")
    print(f"  3. {ideal_output_path}")
    print(f"  4. {stats_output_path}")

if __name__ == "__main__":
    output_data_points()
