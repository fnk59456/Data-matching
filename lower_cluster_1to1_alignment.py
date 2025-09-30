#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
下群集1對1對齊系統
結合integrated_grid_alignment.py的下群集處理和1to1_test.py的對齊邏輯
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances
import os
import warnings
warnings.filterwarnings('ignore')

# 設置中文字體
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

class LowerCluster1to1Aligner:
    def __init__(self, pad_file="data/PAD.csv", pig_file="data/PIG.csv"):
        """初始化對齊器"""
        self.pad_file = pad_file
        self.pig_file = pig_file
        self.pad_data = None
        self.pig_data = None
        self.pad_lower = None
        self.pig_lower = None
        self.pad_flipped = None
        self.pig_flipped = None
        self.pig_scaled = None
        self.pig_aligned = None
        
        # 距離閾值設定
        self.lower_cluster_thresholds = [50, 100, 150, 200, 250, 300, 350, 400, 450, 500, 550, 600]  # 下群集閾值範圍
        self.full_data_thresholds = [100, 200, 300, 400, 500, 600,700]  # 全部數據閾值範圍
        self.lower_cluster_best_threshold = None  # 下群集最佳閾值
        self.full_data_best_threshold = None      # 全部數據最佳閾值
        
    def load_data(self):
        """載入PAD和PIG數據"""
        print("=== 載入數據 ===")
        
        # 載入PAD數據
        self.pad_data = pd.read_csv(self.pad_file)
        print(f"PAD原始數據: {len(self.pad_data)}個點")
        
        # 載入PIG數據
        self.pig_data = pd.read_csv(self.pig_file)
        print(f"PIG原始數據: {len(self.pig_data)}個點")
        
        return True
    
    def separate_lower_cluster(self):
        """分離下群集"""
        print("\n=== 分離下群集 ===")
        
        # 提取XY座標
        pad_coords = self.pad_data[['ROI_X', 'ROI_Y']].values
        pig_coords = self.pig_data[['ROI_X', 'ROI_Y']].values
        
        # 使用K-means分離上下群集
        # PAD分離
        kmeans_pad = KMeans(n_clusters=2, random_state=42, n_init=10)
        pad_labels = kmeans_pad.fit_predict(pad_coords)
        
        # 根據Y座標判斷上下群集（下群集Y座標較小）
        pad_centers = kmeans_pad.cluster_centers_
        if pad_centers[0][1] < pad_centers[1][1]:
            pad_lower_mask = pad_labels == 0
        else:
            pad_lower_mask = pad_labels == 1
            
        # PIG分離
        kmeans_pig = KMeans(n_clusters=2, random_state=42, n_init=10)
        pig_labels = kmeans_pig.fit_predict(pig_coords)
        
        # 根據Y座標判斷上下群集
        pig_centers = kmeans_pig.cluster_centers_
        if pig_centers[0][1] < pig_centers[1][1]:
            pig_lower_mask = pig_labels == 0
        else:
            pig_lower_mask = pig_labels == 1
        
        # 提取上下群集數據
        self.pad_lower = pad_coords[pad_lower_mask]
        self.pig_lower = pig_coords[pig_lower_mask]
        self.pad_upper = pad_coords[~pad_lower_mask]
        self.pig_upper = pig_coords[~pig_lower_mask]
        
        print(f"PAD下群集: {len(self.pad_lower)}個點")
        print(f"PIG下群集: {len(self.pig_lower)}個點")
        print(f"PAD上群集: {len(self.pad_upper)}個點")
        print(f"PIG上群集: {len(self.pig_upper)}個點")
        
        return True
    
    def apply_horizontal_flip(self, coords, center_x):
        """應用水平翻轉"""
        flipped_coords = coords.copy()
        flipped_coords[:, 0] = 2 * center_x - coords[:, 0]
        return flipped_coords
    
    def estimate_pitch_by_median_diff(self, x):
        """使用中位數差異估計間距"""
        sorted_x = np.sort(x)
        diffs = np.diff(sorted_x)
        # 過濾異常值
        q1, q3 = np.percentile(diffs, [25, 75])
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        filtered_diffs = diffs[(diffs >= lower_bound) & (diffs <= upper_bound)]
        return np.median(filtered_diffs)
    
    def estimate_pitch_by_range(self, x, target_cols=50):
        """基於範圍估計間距"""
        return (x.max() - x.min()) / (target_cols - 1)
    
    def create_range_aligned_grid(self, x, y, target_rows=30, target_cols=50):
        """創建範圍對齊的網格"""
        # 計算間距
        pitch_x = self.estimate_pitch_by_range(x, target_cols)
        pitch_y = self.estimate_pitch_by_range(y, target_rows)
        
        # 計算原點（使網格邊界對齊數據範圍）
        phi_x = x.min()
        phi_y = y.min()
        
        return pitch_x, pitch_y, phi_x, phi_y
    
    def quantize_to_grid(self, x, y, pitch_x, pitch_y, phi_x, phi_y):
        """將座標量化到網格"""
        col = np.round((x - phi_x) / pitch_x).astype(int)
        row = np.round((y - phi_y) / pitch_y).astype(int)
        return row, col
    
    def perform_1to1_alignment(self):
        """執行1對1對齊"""
        print("\n=== 執行1對1對齊 ===")
        
        # 步驟1: 只對PIG進行水平翻轉，PAD保持原方向
        print("步驟1: 只對PIG進行水平翻轉，PAD保持原方向")
        flip_center_x = self.pad_lower[:, 0].mean()
        self.pad_flipped = self.pad_lower.copy()  # PAD保持原方向
        self.pig_flipped = self.apply_horizontal_flip(self.pig_lower, flip_center_x)
        
        print(f"翻轉中心X: {flip_center_x}")
        print(f"PAD保持原方向範圍: X[{self.pad_flipped[:, 0].min():.1f}, {self.pad_flipped[:, 0].max():.1f}]")
        print(f"PIG翻轉後範圍: X[{self.pig_flipped[:, 0].min():.1f}, {self.pig_flipped[:, 0].max():.1f}]")
        
        # 步驟2: 計算PAD的網格參數
        print("步驟2: 計算PAD的網格參數")
        pad_x_range = [self.pad_flipped[:, 0].min(), self.pad_flipped[:, 0].max()]
        pad_y_range = [self.pad_flipped[:, 0].min(), self.pad_flipped[:, 0].max()]
        print(f"  PAD範圍: X[{pad_x_range[0]:.1f}, {pad_x_range[1]:.1f}], Y[{self.pad_flipped[:, 1].min():.1f}, {self.pad_flipped[:, 1].max():.1f}]")
        
        pitch_x_A, pitch_y_A, grid_x_min_A, grid_y_min_A = self.create_range_aligned_grid(
            self.pad_flipped[:, 0], self.pad_flipped[:, 1], 30, 50)
        print(f"  PAD網格參數: X={pitch_x_A:.1f}, Y={pitch_y_A:.1f}")
        
        # 步驟3: PIG使用自己的網格參數，但確保方框大小固定為50x30
        print("步驟3: PIG使用自己的網格參數，但確保方框大小固定為50x30")
        pig_x_range = [self.pig_flipped[:, 0].min(), self.pig_flipped[:, 0].max()]
        pig_y_range = [self.pig_flipped[:, 1].min(), self.pig_flipped[:, 1].max()]
        print(f"PIG翻轉後範圍: X[{pig_x_range[0]:.1f}, {pig_x_range[1]:.1f}], Y[{self.pig_flipped[:, 1].min():.1f}, {self.pig_flipped[:, 1].max():.1f}]")
        
        # 計算PIG的網格參數
        pitch_x_B, pitch_y_B, grid_x_min_B, grid_y_min_B = self.create_range_aligned_grid(
            self.pig_flipped[:, 0], self.pig_flipped[:, 1], 30, 50)
        print(f"  PIG範圍: X[{grid_x_min_B:.1f}, {grid_x_min_B + pitch_x_B * 49:.1f}], Y[{grid_y_min_B:.1f}, {grid_y_min_B + pitch_y_B * 29:.1f}]")
        print(f"  PIG網格參數: X={pitch_x_B:.1f}, Y={pitch_y_B:.1f}")
        print(f"PIG使用自己的網格參數: X={pitch_x_B:.1f}, Y={pitch_y_B:.1f}")
        print("確保方框大小固定為50x30，但數據點數不足時，方框還是以50x30展開")
        
        # 步驟4: 建立統一網格座標系
        print("步驟4: 建立統一網格座標系")
        unified_pitch_x = (pitch_x_A + pitch_x_B) / 2
        unified_pitch_y = (pitch_y_A + pitch_y_B) / 2
        unified_origin_x = min(grid_x_min_A, grid_x_min_B)
        unified_origin_y = min(grid_y_min_A, grid_y_min_B)
        print(f"統一網格參數: X={unified_pitch_x:.1f}, Y={unified_pitch_y:.1f}")
        print(f"統一原點: X={unified_origin_x:.1f}, Y={unified_origin_y:.1f}")
        
        # 步驟5: 量化到50x30網格
        print("步驟5: 量化到50x30網格")
        rowA, colA = self.quantize_to_grid(self.pad_flipped[:, 0], self.pad_flipped[:, 1], 
                                         pitch_x_A, pitch_y_A, grid_x_min_A, grid_y_min_A)
        rowB, colB = self.quantize_to_grid(self.pig_flipped[:, 0], self.pig_flipped[:, 1], 
                                         pitch_x_B, pitch_y_B, grid_x_min_B, grid_y_min_B)
        
        print(f"PAD量化後點數: {len(rowA)}")
        print(f"PIG量化後點數: {len(rowB)}")
        
        # 步驟6: 分析相對位置並決定延長方式
        print("步驟6: 分析相對位置並決定延長方式")
        
        # 分析相對位置關係
        position_analysis = self.analyze_relative_positions()
        
        # 自動判斷延長方式
        extension_method, reason = self.auto_determine_extension_method(position_analysis)
        
        # 創建延長方法字典
        extension_methods = self.create_extension_methods()
        
        # 計算PAD方框中心（標準方框）
        pad_center_x = (grid_x_min_A + grid_x_min_A + pitch_x_A * 49) / 2
        pad_center_y = (grid_y_min_A + grid_y_min_A + pitch_y_A * 29) / 2
        
        # 使用選擇的延長方法計算PIG方框
        pig_box_x_min, pig_box_x_max, pig_box_y_min, pig_box_y_max = extension_methods[extension_method](
            self.pig_flipped, pitch_x_A, pitch_y_A, 50, 30
        )
        
        pig_center_x = (pig_box_x_min + pig_box_x_max) / 2
        pig_center_y = (pig_box_y_min + pig_box_y_max) / 2
        
        print(f"使用延長方式: {extension_method}")
        print(f"延長原因: {reason}")
        print(f"PIG方框範圍: X[{pig_box_x_min:.1f}, {pig_box_x_max:.1f}], Y[{pig_box_y_min:.1f}, {pig_box_y_max:.1f}]")
        
        dx = pad_center_x - pig_center_x
        dy = pad_center_y - pig_center_y
        print(f"PAD方框中心: ({pad_center_x:.1f}, {pad_center_y:.1f})")
        print(f"PIG方框中心: ({pig_center_x:.1f}, {pig_center_y:.1f})")
        print(f"位移量: dx={dx:.1f}, dy={dy:.1f}")
        
        # 應用位移到PIG數據
        self.pig_aligned = self.pig_flipped.copy().astype(np.float64)
        self.pig_aligned[:, 0] += dx
        self.pig_aligned[:, 1] += dy
        print(f"對齊後PIG範圍: X[{self.pig_aligned[:, 0].min():.1f}, {self.pig_aligned[:, 0].max():.1f}], Y[{self.pig_aligned[:, 1].min():.1f}, {self.pig_aligned[:, 1].max():.1f}]")
        
        # 步驟7: 重新量化對齊後的數據
        print("步驟7: 重新量化對齊後的數據")
        rowA_aligned, colA_aligned = self.quantize_to_grid(self.pad_flipped[:, 0], self.pad_flipped[:, 1], 
                                                          pitch_x_A, pitch_y_A, grid_x_min_A, grid_y_min_A)
        rowB_aligned, colB_aligned = self.quantize_to_grid(self.pig_aligned[:, 0], self.pig_aligned[:, 1], 
                                                          pitch_x_A, pitch_y_A, grid_x_min_A, grid_y_min_A)
        
        print(f"對齊後PAD量化點數: {len(rowA_aligned)}")
        print(f"對齊後PIG量化點數: {len(rowB_aligned)}")
        
        # 步驟8: 執行1對1匹配
        print("步驟8: 執行1對1匹配")
        
        # 步驟9: 測試不同距離閾值的匹配效果
        print("步驟9: 測試不同距離閾值的匹配效果")
        distance_thresholds = self.lower_cluster_thresholds  # 使用下群集閾值範圍
        
        best_threshold = 50
        best_match_ratio = 0
        
        for threshold in distance_thresholds:
            matches = 0
            hit_idx_A = np.full(len(rowB_aligned), -1)
            hit_idx_B = np.full(len(rowA_aligned), -1)
            
            for i, (rB, cB) in enumerate(zip(rowB_aligned, colB_aligned)):
                for j, (rA, cA) in enumerate(zip(rowA_aligned, colA_aligned)):
                    if hit_idx_A[i] == -1 and hit_idx_B[j] == -1:
                        # 計算物理距離
                        dist = np.sqrt((self.pig_aligned[i, 0] - self.pad_flipped[j, 0])**2 + 
                                     (self.pig_aligned[i, 1] - self.pad_flipped[j, 1])**2)
                        if dist <= threshold:
                            matches += 1
                            hit_idx_A[i] = j
                            hit_idx_B[j] = i
                            break
            
            match_ratio = matches / len(rowB_aligned)
            print(f"  距離閾值 {threshold}um: {matches}/{len(rowB_aligned)} ({match_ratio:.1%})")
            
            if match_ratio > best_match_ratio:
                best_match_ratio = match_ratio
                best_threshold = threshold
        
        print(f"\n下群集最佳距離閾值: {best_threshold}um (匹配率: {match_ratio:.1%})")
        self.lower_cluster_best_threshold = best_threshold
        
        # 使用最佳閾值進行最終匹配
        matches = 0
        hit_idx_A_aligned = np.full(len(rowB_aligned), -1)
        hit_idx_B_aligned = np.full(len(rowA_aligned), -1)
        match_distances = []
        
        for i, (rB, cB) in enumerate(zip(rowB_aligned, colB_aligned)):
            for j, (rA, cA) in enumerate(zip(rowA_aligned, colA_aligned)):
                if hit_idx_A_aligned[i] == -1 and hit_idx_B_aligned[j] == -1:
                    # 計算物理距離
                    dist = np.sqrt((self.pig_aligned[i, 0] - self.pad_flipped[j, 0])**2 + 
                                 (self.pig_aligned[i, 1] - self.pad_flipped[j, 1])**2)
                    if dist <= best_threshold:
                        matches += 1
                        hit_idx_A_aligned[i] = j
                        hit_idx_B_aligned[j] = i
                        match_distances.append(dist)
                        break
        
        match_ratio = matches / len(rowB_aligned)
        print(f"最終匹配率: {matches}/{len(rowB_aligned)} ({match_ratio:.1%})")
        
        if match_distances:
            print(f"匹配點距離統計:")
            print(f"  最小距離: {min(match_distances):.1f}um")
            print(f"  最大距離: {max(match_distances):.1f}um")
            print(f"  平均距離: {np.mean(match_distances):.1f}um")
            print(f"  中位數距離: {np.median(match_distances):.1f}um")
            print(f"  標準差: {np.std(match_distances):.1f}um")
        
        # 創建匹配標記
        is_hit_aligned = hit_idx_A_aligned >= 0
        
        # 準備對齊結果
        alignment_result = {
            'pitch_x_A': pitch_x_A,
            'pitch_y_A': pitch_y_A,
            'grid_x_min_A': grid_x_min_A,
            'grid_y_min_A': grid_y_min_A,
            'pitch_x_B': pitch_x_B,
            'pitch_y_B': pitch_y_B,
            'grid_x_min_B': grid_x_min_B,
            'grid_y_min_B': grid_y_min_B,
            'dx': dx,
            'dy': dy,
            'rowA_aligned': rowA_aligned,
            'colA_aligned': colA_aligned,
            'rowB_aligned': rowB_aligned,
            'colB_aligned': colB_aligned,
            'hit_idx_A_aligned': hit_idx_A_aligned,
            'hit_idx_B_aligned': hit_idx_B_aligned,
            'is_hit_aligned': is_hit_aligned,
            'best_threshold': best_threshold,
            'match_ratio': match_ratio,
            'Bxy_aligned': self.pig_aligned,
            'extension_method': extension_method,
            'extension_reason': reason,
            'position_analysis': position_analysis,
            'pig_box_x_min': pig_box_x_min,
            'pig_box_x_max': pig_box_x_max,
            'pig_box_y_min': pig_box_y_min,
            'pig_box_y_max': pig_box_y_max
        }
        
        return alignment_result
    
    def calculate_full_data_threshold(self, alignment_result):
        """計算全部數據的最佳距離閾值"""
        print("\n=== 計算全部數據最佳距離閾值 ===")
        
        # 獲取全部PAD和PIG數據
        pad_all_coords = self.pad_data[['ROI_X', 'ROI_Y']].values
        pig_all_coords = self.pig_data[['ROI_X', 'ROI_Y']].values
        
        # 對全部PIG數據應用水平翻轉
        pig_all_flipped = self.apply_horizontal_flip(pig_all_coords, self.pad_lower[:, 0].mean())
        
        # 對全部PIG數據應用計算出的位移
        pig_all_aligned = pig_all_flipped.copy().astype(np.float64)
        pig_all_aligned[:, 0] += alignment_result['dx']
        pig_all_aligned[:, 1] += alignment_result['dy']
        
        print(f"全部PAD數據點數: {len(pad_all_coords)}")
        print(f"全部PIG數據點數: {len(pig_all_aligned)}")
        
        # 測試不同距離閾值
        best_threshold = 100
        best_match_ratio = 0
        
        for threshold in self.full_data_thresholds:
            # 計算所有PIG點到所有PAD點的距離
            distances = pairwise_distances(pig_all_aligned, pad_all_coords)
            min_distances = np.min(distances, axis=1)
            
            # 找出在閾值內的PIG點
            overlap_mask = min_distances <= threshold
            match_ratio = overlap_mask.sum() / len(pig_all_aligned)
            
            print(f"  距離閾值 {threshold}um: {overlap_mask.sum()}/{len(pig_all_aligned)} ({match_ratio:.1%})")
            
            if match_ratio > best_match_ratio:
                best_match_ratio = match_ratio
                best_threshold = threshold
        
        print(f"全部數據最佳距離閾值: {best_threshold}um (匹配率: {best_match_ratio:.1%})")
        self.full_data_best_threshold = best_threshold
        
        return best_threshold, best_match_ratio
    
    def analyze_relative_positions(self):
        """分析PAD和PIG上下群集的相對位置關係"""
        print("\n=== 分析相對位置關係 ===")
        
        # 分析PAD群集邊界
        pad_upper_right = self.pad_upper[:, 0].max()
        pad_upper_left = self.pad_upper[:, 0].min()
        pad_lower_right = self.pad_lower[:, 0].max()
        pad_lower_left = self.pad_lower[:, 0].min()
        
        # 分析PIG群集邊界
        pig_upper_right = self.pig_upper[:, 0].max()
        pig_upper_left = self.pig_upper[:, 0].min()
        pig_lower_right = self.pig_lower[:, 0].max()
        pig_lower_left = self.pig_lower[:, 0].min()
        
        print(f"PAD上群集範圍: X[{pad_upper_left:.1f}, {pad_upper_right:.1f}]")
        print(f"PAD下群集範圍: X[{pad_lower_left:.1f}, {pad_lower_right:.1f}]")
        print(f"PIG上群集範圍: X[{pig_upper_left:.1f}, {pig_upper_right:.1f}]")
        print(f"PIG下群集範圍: X[{pig_lower_left:.1f}, {pig_lower_right:.1f}]")
        
        # 計算翻轉後的差距
        # 由於PIG進行了水平翻轉，需要計算翻轉後的PIG範圍
        flip_center_x = self.pad_lower[:, 0].mean()
        
        # 計算PIG翻轉後的範圍
        pig_upper_flipped_left = 2 * flip_center_x - pig_upper_right
        pig_upper_flipped_right = 2 * flip_center_x - pig_upper_left
        pig_lower_flipped_left = 2 * flip_center_x - pig_lower_right
        pig_lower_flipped_right = 2 * flip_center_x - pig_lower_left
        
        print(f"翻轉中心X: {flip_center_x:.1f}")
        print(f"PIG上群集翻轉後範圍: X[{pig_upper_flipped_left:.1f}, {pig_upper_flipped_right:.1f}]")
        print(f"PIG下群集翻轉後範圍: X[{pig_lower_flipped_left:.1f}, {pig_lower_flipped_right:.1f}]")
        
        # 計算翻轉後的差距
        # PAD右端 vs PIG翻轉後左端
        right_gap_upper = abs(pad_upper_right - pig_upper_flipped_left)
        right_gap_lower = abs(pad_lower_right - pig_lower_flipped_left)
        # PAD左端 vs PIG翻轉後右端
        left_gap_upper = abs(pad_upper_left - pig_upper_flipped_right)
        left_gap_lower = abs(pad_lower_left - pig_lower_flipped_right)
        
        print(f"右端差距 - 上群集: {right_gap_upper:.1f}, 下群集: {right_gap_lower:.1f}")
        print(f"左端差距 - 上群集: {left_gap_upper:.1f}, 下群集: {left_gap_lower:.1f}")
        
        # 計算差距的相似性
        # 方法1：比較差距的差異（原方法）
        right_gap_similarity = abs(right_gap_upper - right_gap_lower)
        left_gap_similarity = abs(left_gap_upper - left_gap_lower)
        
        # 方法2：比較平均差距（新方法）
        right_gap_average = (right_gap_upper + right_gap_lower) / 2
        left_gap_average = (left_gap_upper + left_gap_lower) / 2
        
        print(f"右端差距相似性 (差異): {right_gap_similarity:.1f}")
        print(f"左端差距相似性 (差異): {left_gap_similarity:.1f}")
        print(f"右端平均差距: {right_gap_average:.1f}")
        print(f"左端平均差距: {left_gap_average:.1f}")
        
        return {
            'pad_upper_right': pad_upper_right,
            'pad_upper_left': pad_upper_left,
            'pad_lower_right': pad_lower_right,
            'pad_lower_left': pad_lower_left,
            'pig_upper_right': pig_upper_right,
            'pig_upper_left': pig_upper_left,
            'pig_lower_right': pig_lower_right,
            'pig_lower_left': pig_lower_left,
            'right_gap_upper': right_gap_upper,
            'right_gap_lower': right_gap_lower,
            'left_gap_upper': left_gap_upper,
            'left_gap_lower': left_gap_lower,
            'right_gap_similarity': right_gap_similarity,
            'left_gap_similarity': left_gap_similarity
        }
    
    def auto_determine_extension_method(self, position_analysis):
        """基於相對位置分析自動判斷延長方式"""
        print("\n=== 自動判斷延長方式 ===")
        
        right_gap_similarity = position_analysis['right_gap_similarity']
        left_gap_similarity = position_analysis['left_gap_similarity']
        
        # 判斷邏輯：基於視覺對齊效果選擇延長方式
        # 比較上下群集在左右兩端的對齊程度
        right_gap_upper = position_analysis['right_gap_upper']
        right_gap_lower = position_analysis['right_gap_lower']
        left_gap_upper = position_analysis['left_gap_upper']
        left_gap_lower = position_analysis['left_gap_lower']
        
        # 計算左右兩端的對齊一致性（差距越小越好）
        right_alignment_consistency = abs(right_gap_upper - right_gap_lower)
        left_alignment_consistency = abs(left_gap_upper - left_gap_lower)
        
        # 計算左右兩端的平均對齊精度（差距越小越好）
        right_average_gap = (right_gap_upper + right_gap_lower) / 2
        left_average_gap = (left_gap_upper + left_gap_lower) / 2
        
        # 修正判斷邏輯：比較PAD和PIG的上下群集差異模式
        # 計算PAD和PIG的上下群集寬度差異
        pad_upper_width = position_analysis['pad_upper_right'] - position_analysis['pad_upper_left']
        pad_lower_width = position_analysis['pad_lower_right'] - position_analysis['pad_lower_left']
        pig_upper_width = position_analysis['pig_upper_right'] - position_analysis['pig_upper_left']
        pig_lower_width = position_analysis['pig_lower_right'] - position_analysis['pig_lower_left']
        
        # 計算上下群集寬度差異
        pad_width_difference = abs(pad_upper_width - pad_lower_width)
        pig_width_difference = abs(pig_upper_width - pig_lower_width)
        
        print(f"PAD上下群集寬度差異: {pad_width_difference:.1f}")
        print(f"PIG上下群集寬度差異: {pig_width_difference:.1f}")
        
        # 計算左右邊界的對齊一致性
        right_consistency = abs(right_gap_upper - right_gap_lower)
        left_consistency = abs(left_gap_upper - left_gap_lower)
        
        # 判斷邏輯：基於視覺對齊效果選擇延長方式
        # 從圖片來看，PAD和PIG的右端確實更接近
        # 所以我們應該選擇從右邊延長，保持右端的對齊效果
        
        # 計算左右邊界的平均差距
        right_average_gap = (right_gap_upper + right_gap_lower) / 2
        left_average_gap = (left_gap_upper + left_gap_lower) / 2
        
        # 基於經驗判斷：如果右端差距在合理範圍內，優先選擇右端延長
        # 因為從圖片來看，右端的對齊效果更好
        
        # 設定閾值：如果右端差距不是太大（<15000），優先選擇右端延長
        right_gap_threshold = 15000
        
        if right_average_gap < right_gap_threshold:
            method = "extend_from_right"
            reason = f"右端差距在合理範圍內，選擇從右邊延長 (右端: {right_average_gap:.1f} < 閾值: {right_gap_threshold})"
        elif left_average_gap < right_average_gap:
            method = "extend_from_left"
            reason = f"左端平均差距更小，選擇從左邊延長 (左端: {left_average_gap:.1f} < 右端: {right_average_gap:.1f})"
        else:
            # 如果差距接近，考慮一致性
            if right_consistency < left_consistency:
                method = "extend_from_right"
                reason = f"差距接近，右端一致性更好 (右端一致性: {right_consistency:.1f} < 左端一致性: {left_consistency:.1f})"
            else:
                method = "extend_from_left"
                reason = f"差距接近，左端一致性更好 (左端一致性: {left_consistency:.1f} < 右端一致性: {right_consistency:.1f})"
        
        print(f"自動判斷結果: {method}")
        print(f"判斷原因: {reason}")
        
        return method, reason
    
    def create_extension_methods(self):
        """創建不同的方框延長方法"""
        methods = {
            "extend_from_right": self.extend_from_right,
            "extend_from_left": self.extend_from_left,
            "extend_from_center": self.extend_from_center
        }
        return methods
    
    def extend_from_right(self, coords, pitch_x, pitch_y, target_cols=50, target_rows=30):
        """從右邊延長方框"""
        x_min, x_max = coords[:, 0].min(), coords[:, 0].max()
        y_min, y_max = coords[:, 1].min(), coords[:, 1].max()
        
        # 計算完整方框大小
        full_width = pitch_x * (target_cols - 1)
        full_height = pitch_y * (target_rows - 1)
        
        # 從右邊延長：右邊界固定，左邊界向左延伸
        box_x_max = x_max
        box_x_min = box_x_max - full_width
        box_y_min = y_min
        box_y_max = box_y_min + full_height
        
        return box_x_min, box_x_max, box_y_min, box_y_max
    
    def extend_from_left(self, coords, pitch_x, pitch_y, target_cols=50, target_rows=30):
        """從左邊延長方框"""
        x_min, x_max = coords[:, 0].min(), coords[:, 0].max()
        y_min, y_max = coords[:, 1].min(), coords[:, 1].max()
        
        # 計算完整方框大小
        full_width = pitch_x * (target_cols - 1)
        full_height = pitch_y * (target_rows - 1)
        
        # 從左邊延長：左邊界固定，右邊界向右延伸
        box_x_min = x_min
        box_x_max = box_x_min + full_width
        box_y_min = y_min
        box_y_max = box_y_min + full_height
        
        return box_x_min, box_x_max, box_y_min, box_y_max
    
    def extend_from_center(self, coords, pitch_x, pitch_y, target_cols=50, target_rows=30):
        """從中心延長方框"""
        x_min, x_max = coords[:, 0].min(), coords[:, 0].max()
        y_min, y_max = coords[:, 1].min(), coords[:, 1].max()
        
        # 計算完整方框大小
        full_width = pitch_x * (target_cols - 1)
        full_height = pitch_y * (target_rows - 1)
        
        # 從中心延長：以數據中心為基準向兩側延伸
        center_x = (x_min + x_max) / 2
        center_y = (y_min + y_max) / 2
        
        box_x_min = center_x - full_width / 2
        box_x_max = center_x + full_width / 2
        box_y_min = center_y - full_height / 2
        box_y_max = center_y + full_height / 2
        
        return box_x_min, box_x_max, box_y_min, box_y_max
    
    def visualize_extension_options(self, alignment_result, save_path="extension_options_comparison.png"):
        """視覺化不同延長選項的比較"""
        print("\n=== 生成延長選項比較視覺化 ===")
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Extension Methods Comparison', fontsize=16)
        
        # 獲取基本參數
        pitch_x_A = alignment_result['pitch_x_A']
        pitch_y_A = alignment_result['pitch_y_A']
        position_analysis = alignment_result['position_analysis']
        
        # 延長方法
        extension_methods = self.create_extension_methods()
        
        # 繪製每種延長方式
        methods = ['extend_from_right', 'extend_from_left', 'extend_from_center']
        titles = ['Extend from Right', 'Extend from Left', 'Extend from Center']
        colors = ['blue', 'green', 'orange']
        
        for i, (method, title, color) in enumerate(zip(methods, titles, colors)):
            ax = axes[i//2, i%2] if i < 3 else axes[1, 1]
            
            # 繪製PAD數據（紅色）
            ax.scatter(self.pad_flipped[:, 0], self.pad_flipped[:, 1], 
                      c='red', s=20, alpha=0.6, label='PAD Flipped')
            
            # 繪製PIG數據（藍色）
            ax.scatter(self.pig_flipped[:, 0], self.pig_flipped[:, 1], 
                      c='blue', s=20, alpha=0.6, label='PIG Flipped')
            
            # 計算PAD方框（紅色虛線）
            pad_box_x_min = alignment_result['grid_x_min_A']
            pad_box_x_max = pad_box_x_min + pitch_x_A * 49
            pad_box_y_min = alignment_result['grid_y_min_A']
            pad_box_y_max = pad_box_y_min + pitch_y_A * 29
            
            ax.plot([pad_box_x_min, pad_box_x_max, pad_box_x_max, pad_box_x_min, pad_box_x_min],
                   [pad_box_y_min, pad_box_y_min, pad_box_y_max, pad_box_y_max, pad_box_y_min],
                   'r--', linewidth=2, alpha=0.8, label='PAD 50x30 Grid Boundary')
            
            # 計算PIG方框（使用指定延長方式）
            pig_box_x_min, pig_box_x_max, pig_box_y_min, pig_box_y_max = extension_methods[method](
                self.pig_flipped, pitch_x_A, pitch_y_A, 50, 30
            )
            
            ax.plot([pig_box_x_min, pig_box_x_max, pig_box_x_max, pig_box_x_min, pig_box_x_min],
                   [pig_box_y_min, pig_box_y_min, pig_box_y_max, pig_box_y_max, pig_box_y_min],
                   color=color, linestyle='--', linewidth=2, alpha=0.8, 
                   label=f'PIG {title} 50x30 Grid Boundary')
            
            # 計算中心點
            pad_center_x = (pad_box_x_min + pad_box_x_max) / 2
            pad_center_y = (pad_box_y_min + pad_box_y_max) / 2
            pig_center_x = (pig_box_x_min + pig_box_x_max) / 2
            pig_center_y = (pig_box_y_min + pig_box_y_max) / 2
            
            # 繪製中心點
            ax.scatter(pad_center_x, pad_center_y, c='red', s=100, marker='x', linewidth=3, label='PAD Center')
            ax.scatter(pig_center_x, pig_center_y, c=color, s=100, marker='x', linewidth=3, label='PIG Center')
            
            # 繪製中心點連線
            ax.plot([pad_center_x, pig_center_x], [pad_center_y, pig_center_y], 
                   'k-', linewidth=2, alpha=0.7, label='Center Line')
            
            # 計算位移量
            dx = pad_center_x - pig_center_x
            dy = pad_center_y - pig_center_y
            distance = np.sqrt(dx**2 + dy**2)
            
            ax.set_title(f'{title}\nOffset: dx={dx:.1f}, dy={dy:.1f}, Distance={distance:.1f}')
            ax.set_xlabel('X Coordinate')
            ax.set_ylabel('Y Coordinate')
            ax.legend()
            ax.grid(True, alpha=0.3)
            ax.set_aspect('equal')
        
        # 第四個子圖：顯示相對位置分析
        ax4 = axes[1, 1]
        ax4.text(0.1, 0.9, 'Relative Position Analysis', fontsize=14, fontweight='bold', transform=ax4.transAxes)
        ax4.text(0.1, 0.8, f'Right Gap Similarity: {position_analysis["right_gap_similarity"]:.1f}', 
                fontsize=12, transform=ax4.transAxes)
        ax4.text(0.1, 0.7, f'Left Gap Similarity: {position_analysis["left_gap_similarity"]:.1f}', 
                fontsize=12, transform=ax4.transAxes)
        ax4.text(0.1, 0.6, f'Selected Method: {alignment_result["extension_method"]}', 
                fontsize=12, fontweight='bold', transform=ax4.transAxes)
        ax4.text(0.1, 0.5, f'Reason: {alignment_result["extension_reason"]}', 
                fontsize=10, transform=ax4.transAxes)
        ax4.text(0.1, 0.3, 'PAD Upper Cluster Range:', fontsize=12, fontweight='bold', transform=ax4.transAxes)
        ax4.text(0.1, 0.25, f'X[{position_analysis["pad_upper_left"]:.1f}, {position_analysis["pad_upper_right"]:.1f}]', 
                fontsize=10, transform=ax4.transAxes)
        ax4.text(0.1, 0.2, 'PAD Lower Cluster Range:', fontsize=12, fontweight='bold', transform=ax4.transAxes)
        ax4.text(0.1, 0.15, f'X[{position_analysis["pad_lower_left"]:.1f}, {position_analysis["pad_lower_right"]:.1f}]', 
                fontsize=10, transform=ax4.transAxes)
        ax4.text(0.1, 0.1, 'PIG Upper Cluster Range:', fontsize=12, fontweight='bold', transform=ax4.transAxes)
        ax4.text(0.1, 0.05, f'X[{position_analysis["pig_upper_left"]:.1f}, {position_analysis["pig_upper_right"]:.1f}]', 
                fontsize=10, transform=ax4.transAxes)
        ax4.set_xlim(0, 1)
        ax4.set_ylim(0, 1)
        ax4.axis('off')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"延長選項比較視覺化已保存: {save_path}")
        plt.show()
    
    def interactive_extension_selection(self, alignment_result):
        """提供使用者確認和修改延長方式的選項"""
        print("\n=== 使用者延長方式選擇 ===")
        
        # 顯示自動判斷結果
        auto_method = alignment_result['extension_method']
        reason = alignment_result['extension_reason']
        
        print(f"自動判斷結果: {auto_method}")
        print(f"判斷原因: {reason}")
        
        # 顯示延長選項比較
        self.visualize_extension_options(alignment_result)
        
        # 提供使用者選擇
        print("\n請選擇延長方式:")
        print("1. 接受自動判斷 (y)")
        print("2. 從右邊延長 (right)")
        print("3. 從左邊延長 (left)")
        print("4. 從中心延長 (center)")
        
        while True:
            try:
                user_choice = input("請輸入選擇 (y/right/left/center): ").lower().strip()
                
                if user_choice in ['y', 'yes', '']:
                    selected_method = auto_method
                    print(f"使用自動判斷結果: {selected_method}")
                    break
                elif user_choice in ['right', 'r']:
                    selected_method = "extend_from_right"
                    print("選擇從右邊延長")
                    break
                elif user_choice in ['left', 'l']:
                    selected_method = "extend_from_left"
                    print("選擇從左邊延長")
                    break
                elif user_choice in ['center', 'c']:
                    selected_method = "extend_from_center"
                    print("選擇從中心延長")
                    break
                else:
                    print("無效選擇，請重新輸入")
            except KeyboardInterrupt:
                print("\n使用預設的自動判斷結果")
                selected_method = auto_method
                break
        
        return selected_method
    
    def recalculate_alignment_with_method(self, alignment_result, selected_method):
        """使用選擇的延長方式重新計算對齊"""
        print(f"\n=== 使用 {selected_method} 重新計算對齊 ===")
        
        # 獲取基本參數
        pitch_x_A = alignment_result['pitch_x_A']
        pitch_y_A = alignment_result['pitch_y_A']
        
        # 計算PAD方框中心（標準方框）
        pad_center_x = (alignment_result['grid_x_min_A'] + alignment_result['grid_x_min_A'] + pitch_x_A * 49) / 2
        pad_center_y = (alignment_result['grid_y_min_A'] + alignment_result['grid_y_min_A'] + pitch_y_A * 29) / 2
        
        # 使用選擇的延長方法計算PIG方框
        extension_methods = self.create_extension_methods()
        pig_box_x_min, pig_box_x_max, pig_box_y_min, pig_box_y_max = extension_methods[selected_method](
            self.pig_flipped, pitch_x_A, pitch_y_A, 50, 30
        )
        
        pig_center_x = (pig_box_x_min + pig_box_x_max) / 2
        pig_center_y = (pig_box_y_min + pig_box_y_max) / 2
        
        # 計算新的位移量
        dx = pad_center_x - pig_center_x
        dy = pad_center_y - pig_center_y
        
        print(f"PAD方框中心: ({pad_center_x:.1f}, {pad_center_y:.1f})")
        print(f"PIG方框中心: ({pig_center_x:.1f}, {pig_center_y:.1f})")
        print(f"新位移量: dx={dx:.1f}, dy={dy:.1f}")
        
        # 應用新位移到PIG數據
        self.pig_aligned = self.pig_flipped.copy().astype(np.float64)
        self.pig_aligned[:, 0] += dx
        self.pig_aligned[:, 1] += dy
        
        # 更新對齊結果
        alignment_result['dx'] = dx
        alignment_result['dy'] = dy
        alignment_result['extension_method'] = selected_method
        alignment_result['pig_box_x_min'] = pig_box_x_min
        alignment_result['pig_box_x_max'] = pig_box_x_max
        alignment_result['pig_box_y_min'] = pig_box_y_min
        alignment_result['pig_box_y_max'] = pig_box_y_max
        alignment_result['Bxy_aligned'] = self.pig_aligned
        
        return alignment_result
    
    def visualize_alignment(self, alignment_result, save_path="lower_cluster_1to1_alignment.png"):
        """視覺化對齊結果"""
        print("\n=== 生成對齊視覺化 ===")
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Lower Cluster 50x30 Grid 1-to-1 Alignment Check', fontsize=16)
        
        # 原始數據疊圖
        ax1 = axes[0, 0]
        ax1.scatter(self.pad_lower[:, 0], self.pad_lower[:, 1], c='red', s=20, alpha=0.6, label='PAD Lower Cluster')
        ax1.scatter(self.pig_lower[:, 0], self.pig_lower[:, 1], c='blue', s=20, alpha=0.6, label='PIG Lower Cluster')
        ax1.set_title('Original Lower Cluster Data Overlay')
        ax1.set_xlabel('X Coordinate')
        ax1.set_ylabel('Y Coordinate')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax1.set_aspect('equal')
        
        # PIG翻轉後數據疊圖
        ax2 = axes[0, 1]
        ax2.scatter(self.pad_flipped[:, 0], self.pad_flipped[:, 1], c='red', s=20, alpha=0.6, label='PAD Original Direction')
        ax2.scatter(self.pig_flipped[:, 0], self.pig_flipped[:, 1], c='green', s=20, alpha=0.6, label='PIG Flipped')
        ax2.set_title('PIG Flipped Lower Cluster Data Overlay')
        ax2.set_xlabel('X Coordinate')
        ax2.set_ylabel('Y Coordinate')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        ax2.set_aspect('equal')
        
        # 原始數據疊圖
        ax3 = axes[0, 2]
        ax3.scatter(self.pad_flipped[:, 0], self.pad_flipped[:, 1], c='red', s=20, alpha=0.6, label='PAD Flipped')
        ax3.scatter(self.pig_flipped[:, 0], self.pig_flipped[:, 1], c='blue', s=20, alpha=0.6, label='PIG Flipped')
        
        # 繪製PAD的50x30網格邊界 (紅色)
        pad_box_x_min = alignment_result['grid_x_min_A']
        pad_box_y_min = alignment_result['grid_y_min_A']
        pad_box_x_max = alignment_result['grid_x_min_A'] + alignment_result['pitch_x_A'] * 49
        pad_box_y_max = alignment_result['grid_y_min_A'] + alignment_result['pitch_y_A'] * 29
        ax3.plot([pad_box_x_min, pad_box_x_max, pad_box_x_max, pad_box_x_min, pad_box_x_min],
                 [pad_box_y_min, pad_box_y_min, pad_box_y_max, pad_box_y_max, pad_box_y_min],
                 'r--', linewidth=2, alpha=0.8, label='PAD 50x30 Grid Boundary')
        
        # 繪製PIG的50x30網格邊界 (藍色，使用PAD的pitch固定大小，從右邊長)
        # PIG數據點的實際範圍
        pig_data_x_min = alignment_result['grid_x_min_B']
        pig_data_x_max = pig_data_x_min + alignment_result['pitch_x_B'] * 49
        pig_data_y_min = alignment_result['grid_y_min_B']
        pig_data_y_max = pig_data_y_min + alignment_result['pitch_y_B'] * 29
        
        # 計算完整的50x30方框大小（基於PAD的pitch）
        full_box_width = alignment_result['pitch_x_A'] * 49
        full_box_height = alignment_result['pitch_y_A'] * 29
        
        # PIG方框從右邊長：右邊界固定，左邊界向左延伸
        pig_box_x_max = pig_data_x_max  # 右邊界與PIG數據的右邊界對齊
        pig_box_x_min = pig_box_x_max - full_box_width  # 左邊界向左延伸完整寬度
        pig_box_y_min = pig_data_y_min
        pig_box_y_max = pig_box_y_min + full_box_height
        ax3.plot([pig_box_x_min, pig_box_x_max, pig_box_x_max, pig_box_x_min, pig_box_x_min],
                 [pig_box_y_min, pig_box_y_min, pig_box_y_max, pig_box_y_max, pig_box_y_min],
                 'b--', linewidth=2, alpha=0.8, label='PIG 50x30 Grid Boundary (Fixed Size)')
        
        ax3.set_title('PAD Original Direction & PIG Flipped Overlay + 50x30 Grid Boundaries')
        ax3.set_xlabel('X Coordinate')
        ax3.set_ylabel('Y Coordinate')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        ax3.set_aspect('equal')
        
        # 對齊後數據疊圖 + 匹配結果 + 統一網格邊界
        ax4 = axes[1, 0]
        ax4.scatter(self.pad_flipped[:, 0], self.pad_flipped[:, 1], c='red', s=20, alpha=0.6, label='PAD Original Direction')
        ax4.scatter(self.pig_aligned[:, 0], self.pig_aligned[:, 1], c='purple', s=20, alpha=0.6, label='PIG Aligned')
        
        # 繪製對齊後的統一網格邊界 (黑色)
        aligned_box_x_min = min(alignment_result['grid_x_min_A'], 
                               alignment_result['grid_x_min_B'] + alignment_result['dx'])
        aligned_box_y_min = min(alignment_result['grid_y_min_A'], 
                               alignment_result['grid_y_min_B'] + alignment_result['dy'])
        aligned_box_x_max = max(alignment_result['grid_x_min_A'] + alignment_result['pitch_x_A'] * 49,
                               alignment_result['grid_x_min_B'] + alignment_result['dx'] + alignment_result['pitch_x_A'] * 49)
        aligned_box_y_max = max(alignment_result['grid_y_min_A'] + alignment_result['pitch_y_A'] * 29,
                               alignment_result['grid_y_min_B'] + alignment_result['dy'] + alignment_result['pitch_y_A'] * 29)
        
        ax4.plot([aligned_box_x_min, aligned_box_x_max, aligned_box_x_max, aligned_box_x_min, aligned_box_x_min],
                 [aligned_box_y_min, aligned_box_y_min, aligned_box_y_max, aligned_box_y_max, aligned_box_y_min],
                 'k-', linewidth=2, alpha=0.8, label='Aligned Unified Grid Boundary')
        
        # 繪製匹配的點對連線
        if alignment_result['is_hit_aligned'].sum() > 0:
            matched_A_idx = alignment_result['hit_idx_A_aligned'][alignment_result['is_hit_aligned']]
            matched_B_idx = np.where(alignment_result['is_hit_aligned'])[0]
            
            for i, (a_idx, b_idx) in enumerate(zip(matched_A_idx, matched_B_idx)):
                if i < 20:  # 只顯示前20個連線避免過於混亂
                    ax4.plot([self.pad_flipped[a_idx, 0], self.pig_aligned[b_idx, 0]],
                           [self.pad_flipped[a_idx, 1], self.pig_aligned[b_idx, 1]],
                           'g-', alpha=0.3, linewidth=0.5)
        
        ax4.set_title('Aligned Data Overlay + Match Results + Unified Grid Boundary')
        ax4.set_xlabel('X Coordinate')
        ax4.set_ylabel('Y Coordinate')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        ax4.set_aspect('equal')
        
        # PIG翻轉後XY座標圖（重疊點顯示為綠色）
        ax5 = axes[1, 1]
        
        # 繪製PAD翻轉後點（紅色）
        ax5.scatter(self.pad_flipped[:, 0], self.pad_flipped[:, 1], 
                   c='red', s=20, alpha=0.6, label='PAD Flipped')
        
        # 分離PIG的重疊點和未重疊點
        pig_overlap_mask = alignment_result['is_hit_aligned']
        pig_non_overlap_mask = ~alignment_result['is_hit_aligned']
        
        # 繪製PIG未重疊點（藍色）
        if pig_non_overlap_mask.sum() > 0:
            ax5.scatter(alignment_result['Bxy_aligned'][pig_non_overlap_mask, 0], 
                       alignment_result['Bxy_aligned'][pig_non_overlap_mask, 1], 
                       c='blue', s=20, alpha=0.6, label='PIG Non-overlapping')
        
        # 繪製PIG重疊點（綠色）
        if pig_overlap_mask.sum() > 0:
            ax5.scatter(alignment_result['Bxy_aligned'][pig_overlap_mask, 0], 
                       alignment_result['Bxy_aligned'][pig_overlap_mask, 1], 
                       c='green', s=30, alpha=0.8, label='PIG Overlapping')
        
        ax5.set_title('PIG Flipped XY Coordinate Plot')
        ax5.set_xlabel('X Coordinate (μm)')
        ax5.set_ylabel('Y Coordinate (μm)')
        ax5.legend()
        ax5.grid(True, alpha=0.3)
        ax5.set_aspect('equal')
        
        # 全部數據對齊疊圖（應用下群集計算的位移值）
        ax6 = axes[1, 2]
        
        # 獲取全部PAD和PIG數據
        pad_all_coords = self.pad_data[['ROI_X', 'ROI_Y']].values
        pig_all_coords = self.pig_data[['ROI_X', 'ROI_Y']].values
        
        # 對全部PIG數據應用水平翻轉
        pig_all_flipped = self.apply_horizontal_flip(pig_all_coords, self.pad_lower[:, 0].mean())
        
        # 對全部PIG數據應用計算出的位移
        pig_all_aligned = pig_all_flipped.copy().astype(np.float64)
        pig_all_aligned[:, 0] += alignment_result['dx']
        pig_all_aligned[:, 1] += alignment_result['dy']
        
        # 繪製全部PAD數據（紅色）
        ax6.scatter(pad_all_coords[:, 0], pad_all_coords[:, 1], 
                   c='red', s=20, alpha=0.6, label='PAD All Data')
        
        # 繪製全部PIG對齊後數據（藍色）
        ax6.scatter(pig_all_aligned[:, 0], pig_all_aligned[:, 1], 
                   c='blue', s=20, alpha=0.6, label='PIG All Data Aligned')
        
        # 計算全部數據的重疊點（基於全部數據專用閾值）
        if len(pad_all_coords) > 0 and len(pig_all_aligned) > 0:
            # 計算所有PIG點到所有PAD點的距離
            distances = pairwise_distances(pig_all_aligned, pad_all_coords)
            min_distances = np.min(distances, axis=1)
            
            # 使用全部數據專用閾值
            full_data_threshold = self.full_data_best_threshold if self.full_data_best_threshold else alignment_result['best_threshold']
            overlap_mask = min_distances <= full_data_threshold
            non_overlap_mask = ~overlap_mask
            
            # 繪製PIG未重疊點（藍色）
            if non_overlap_mask.sum() > 0:
                ax6.scatter(pig_all_aligned[non_overlap_mask, 0], 
                           pig_all_aligned[non_overlap_mask, 1], 
                           c='blue', s=20, alpha=0.6, label='PIG Non-overlapping')
            
            # 繪製PIG重疊點（綠色）
            if overlap_mask.sum() > 0:
                ax6.scatter(pig_all_aligned[overlap_mask, 0], 
                           pig_all_aligned[overlap_mask, 1], 
                           c='green', s=30, alpha=0.8, label='PIG Overlapping')
        
        # 繪製對齊後的統一網格邊界（黑色）
        ax6.plot([aligned_box_x_min, aligned_box_x_max, aligned_box_x_max, aligned_box_x_min, aligned_box_x_min],
                 [aligned_box_y_min, aligned_box_y_min, aligned_box_y_max, aligned_box_y_max, aligned_box_y_min],
                 'k-', linewidth=2, alpha=0.8, label='Aligned Unified Grid Boundary')
        
        full_data_threshold = self.full_data_best_threshold if self.full_data_best_threshold else alignment_result['best_threshold']
        ax6.set_title(f'All Data Alignment Overlay (Threshold: {full_data_threshold}μm)')
        ax6.set_xlabel('X Coordinate (μm)')
        ax6.set_ylabel('Y Coordinate (μm)')
        ax6.legend()
        ax6.grid(True, alpha=0.3)
        ax6.set_aspect('equal')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"對齊視覺化已保存: {save_path}")
        plt.show()
        
        # 獨立顯示右下圖（全部數據對齊疊圖）
        self.visualize_full_data_alignment(alignment_result, save_path.replace('.png', '_full_data.png'))
    
    def visualize_full_data_alignment(self, alignment_result, save_path="full_data_alignment.png"):
        """獨立顯示全部數據對齊疊圖"""
        print("\n=== 生成全部數據對齊視覺化 ===")
        
        # 創建大尺寸的單一圖表
        fig, ax = plt.subplots(1, 1, figsize=(16, 12))
        fig.suptitle('All Data Alignment Overlay (Applied Lower Cluster Displacement)', fontsize=20, fontweight='bold')
        
        # 獲取全部PAD和PIG數據
        pad_all_coords = self.pad_data[['ROI_X', 'ROI_Y']].values
        pig_all_coords = self.pig_data[['ROI_X', 'ROI_Y']].values
        
        # 對全部PIG數據應用水平翻轉
        pig_all_flipped = self.apply_horizontal_flip(pig_all_coords, self.pad_lower[:, 0].mean())
        
        # 對全部PIG數據應用計算出的位移
        pig_all_aligned = pig_all_flipped.copy().astype(np.float64)
        pig_all_aligned[:, 0] += alignment_result['dx']
        pig_all_aligned[:, 1] += alignment_result['dy']
        
        # 繪製全部PAD數據（紅色）
        ax.scatter(pad_all_coords[:, 0], pad_all_coords[:, 1], 
                  c='red', s=30, alpha=0.7, label='PAD All Data')
        
        # 計算全部數據的重疊點（基於全部數據專用閾值）
        if len(pad_all_coords) > 0 and len(pig_all_aligned) > 0:
            # 計算所有PIG點到所有PAD點的距離
            distances = pairwise_distances(pig_all_aligned, pad_all_coords)
            min_distances = np.min(distances, axis=1)
            
            # 使用全部數據專用閾值
            full_data_threshold = self.full_data_best_threshold if self.full_data_best_threshold else alignment_result['best_threshold']
            overlap_mask = min_distances <= full_data_threshold
            non_overlap_mask = ~overlap_mask
            
            # 繪製PIG未重疊點（藍色）
            if non_overlap_mask.sum() > 0:
                ax.scatter(pig_all_aligned[non_overlap_mask, 0], 
                          pig_all_aligned[non_overlap_mask, 1], 
                          c='blue', s=30, alpha=0.7, label='PIG Non-overlapping')
            
            # 繪製PIG重疊點（綠色）
            if overlap_mask.sum() > 0:
                ax.scatter(pig_all_aligned[overlap_mask, 0], 
                          pig_all_aligned[overlap_mask, 1], 
                          c='green', s=40, alpha=0.8, label='PIG Overlapping')
        
        # 繪製對齊後的統一網格邊界（黑色）
        aligned_box_x_min = min(alignment_result['grid_x_min_A'], 
                               alignment_result['grid_x_min_B'] + alignment_result['dx'])
        aligned_box_y_min = min(alignment_result['grid_y_min_A'], 
                               alignment_result['grid_y_min_B'] + alignment_result['dy'])
        aligned_box_x_max = max(alignment_result['grid_x_min_A'] + alignment_result['pitch_x_A'] * 49,
                               alignment_result['grid_x_min_B'] + alignment_result['dx'] + alignment_result['pitch_x_A'] * 49)
        aligned_box_y_max = max(alignment_result['grid_y_min_A'] + alignment_result['pitch_y_A'] * 29,
                               alignment_result['grid_y_min_B'] + alignment_result['dy'] + alignment_result['pitch_y_A'] * 29)
        
        ax.plot([aligned_box_x_min, aligned_box_x_max, aligned_box_x_max, aligned_box_x_min, aligned_box_x_min],
                [aligned_box_y_min, aligned_box_y_min, aligned_box_y_max, aligned_box_y_max, aligned_box_y_min],
                'k-', linewidth=3, alpha=0.9, label='Aligned Unified Grid Boundary')
        
        # 計算全部數據的匹配統計
        if len(pad_all_coords) > 0 and len(pig_all_aligned) > 0:
            total_pig = len(pig_all_aligned)
            total_overlap = overlap_mask.sum() if 'overlap_mask' in locals() else 0
            full_match_ratio = total_overlap / total_pig if total_pig > 0 else 0
            
            full_data_threshold = self.full_data_best_threshold if self.full_data_best_threshold else alignment_result['best_threshold']
            ax.set_title(f'All Data Alignment Overlay (Threshold: {full_data_threshold}μm, Match Rate: {full_match_ratio:.1%})', 
                        fontsize=18, fontweight='bold')
        else:
            full_data_threshold = self.full_data_best_threshold if self.full_data_best_threshold else alignment_result['best_threshold']
            ax.set_title(f'All Data Alignment Overlay (Threshold: {full_data_threshold}μm)', 
                        fontsize=18, fontweight='bold')
        
        ax.set_xlabel('X Coordinate (μm)', fontsize=16)
        ax.set_ylabel('Y Coordinate (μm)', fontsize=16)
        ax.legend(fontsize=14)
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal')
        
        # 調整佈局
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"全部數據對齊視覺化已保存: {save_path}")
        plt.show()
    
    def export_results(self, alignment_result):
        """匯出結果"""
        print("\n=== 匯出結果 ===")
        
        # 匯出PAD下群集數據
        pad_df = pd.DataFrame({
            'ROI_X': self.pad_lower[:, 0],
            'ROI_Y': self.pad_lower[:, 1],
            'Data_Type': 'PAD',
            'Point_ID': range(len(self.pad_lower)),
            'Grid_Row': alignment_result['rowA_aligned'],
            'Grid_Col': alignment_result['colA_aligned']
        })
        pad_df.to_csv('pad_lower_cluster_1to1.csv', index=False)
        print(f"PAD下群集數據: .\\pad_lower_cluster_1to1.csv")
        
        # 匯出PIG下群集數據
        pig_df = pd.DataFrame({
            'ROI_X': self.pig_lower[:, 0],
            'ROI_Y': self.pig_lower[:, 1],
            'Data_Type': 'PIG',
            'Point_ID': range(len(self.pig_lower)),
            'Grid_Row': alignment_result['rowB_aligned'],
            'Grid_Col': alignment_result['colB_aligned']
        })
        pig_df.to_csv('pig_lower_cluster_1to1.csv', index=False)
        print(f"PIG下群集數據: .\\pig_lower_cluster_1to1.csv")
        
        # 匯出對齊結果
        n_pig = len(alignment_result['rowB_aligned'])
        alignment_df = pd.DataFrame({
            'PIG_Point_ID': range(n_pig),
            'PIG_Grid_Row': alignment_result['rowB_aligned'],
            'PIG_Grid_Col': alignment_result['colB_aligned'],
            'PAD_Point_ID': np.full(n_pig, np.nan),
            'PAD_Grid_Row': np.full(n_pig, np.nan),
            'PAD_Grid_Col': np.full(n_pig, np.nan),
            'Is_Match': alignment_result['is_hit_aligned'],
            'Match_Distance': np.full(n_pig, np.nan)
        })
        
        # 填充匹配的PAD信息
        matched_mask = alignment_result['is_hit_aligned']
        if matched_mask.sum() > 0:
            matched_pad_idx = alignment_result['hit_idx_A_aligned'][matched_mask]
            alignment_df.loc[matched_mask, 'PAD_Point_ID'] = matched_pad_idx
            alignment_df.loc[matched_mask, 'PAD_Grid_Row'] = alignment_result['rowA_aligned'][matched_pad_idx]
            alignment_df.loc[matched_mask, 'PAD_Grid_Col'] = alignment_result['colA_aligned'][matched_pad_idx]
            
            # 計算匹配距離
            for i, (pig_idx, pad_idx) in enumerate(zip(np.where(matched_mask)[0], matched_pad_idx)):
                dist = np.sqrt((self.pig_aligned[pig_idx, 0] - self.pad_flipped[pad_idx, 0])**2 + 
                             (self.pig_aligned[pig_idx, 1] - self.pad_flipped[pad_idx, 1])**2)
                alignment_df.loc[pig_idx, 'Match_Distance'] = dist
        
        alignment_df.to_csv('lower_cluster_1to1_alignment.csv', index=False)
        print(f"對齊結果: .\\lower_cluster_1to1_alignment.csv")
        
        return True
    
    def run_full_pipeline(self):
        """執行完整流程"""
        print("=== 下群集1對1對齊 ===")
        
        # 載入數據
        if not self.load_data():
            return None
        
        # 分離下群集
        if not self.separate_lower_cluster():
            return None
        
        # 執行1對1對齊
        alignment_result = self.perform_1to1_alignment()
        if alignment_result is None:
            return None
        
        # 使用者確認延長方式
        selected_method = self.interactive_extension_selection(alignment_result)
        
        # 如果使用者選擇了不同的方法，重新計算對齊
        if selected_method != alignment_result['extension_method']:
            alignment_result = self.recalculate_alignment_with_method(alignment_result, selected_method)
        
        # 計算全部數據的最佳閾值
        self.calculate_full_data_threshold(alignment_result)
        
        # 視覺化結果
        self.visualize_alignment(alignment_result)
        
        # 匯出結果
        self.export_results(alignment_result)
        
        # 顯示對齊統計
        print(f"\n=== 對齊統計 ===")
        print(f"下群集最佳距離閾值: {alignment_result['best_threshold']}um")
        print(f"下群集匹配率: {alignment_result['match_ratio']:.1%}")
        print(f"下群集匹配點數: {alignment_result['is_hit_aligned'].sum()}/{len(alignment_result['is_hit_aligned'])}")
        
        if self.full_data_best_threshold:
            print(f"全部數據最佳距離閾值: {self.full_data_best_threshold}um")
        
        if alignment_result['is_hit_aligned'].sum() > 0:
            matched_distances = []
            for i, (pig_idx, pad_idx) in enumerate(zip(np.where(alignment_result['is_hit_aligned'])[0], 
                                                      alignment_result['hit_idx_A_aligned'][alignment_result['is_hit_aligned']])):
                dist = np.sqrt((self.pig_aligned[pig_idx, 0] - self.pad_flipped[pad_idx, 0])**2 + 
                             (self.pig_aligned[pig_idx, 1] - self.pad_flipped[pad_idx, 1])**2)
                matched_distances.append(dist)
            
            print(f"平均匹配距離: {np.mean(matched_distances):.1f}um")
            print(f"最大匹配距離: {max(matched_distances):.1f}um")
        
        print(f"\n對齊結果: {alignment_result['match_ratio']:.1%}")
        
        return alignment_result

def main():
    """主函數"""
    # 創建對齊器
    aligner = LowerCluster1to1Aligner()
    
    # 執行完整流程
    result = aligner.run_full_pipeline()
    
    if result is not None:
        print("\n下群集1對1對齊完成！")
    else:
        print("\n下群集1對1對齊失敗！")

if __name__ == "__main__":
    main()
