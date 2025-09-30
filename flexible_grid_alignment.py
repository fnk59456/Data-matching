# flexible_grid_alignment.py
# -*- coding: utf-8 -*-
"""
靈活的網格對齊方法
================
可以處理不同傾斜程度的物料，提供多種角度檢測策略
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

class FlexibleGridAligner:
    """靈活的網格對齊器"""
    
    def __init__(self, points, grid_rows=30, grid_cols=50):
        self.points = np.array(points, dtype=float)
        self.grid_rows = grid_rows
        self.grid_cols = grid_cols
        self.grid_origin = None
        self.grid_spacing = None
        self.grid_angle = 0.0
    
    def detect_orientation_with_tolerance(self, points, max_angle_degrees=30):
        """
        帶容差的網格方向檢測
        max_angle_degrees: 最大允許旋轉角度
        """
        if len(points) < 10:
            return 0.0, "insufficient_points"
        
        # 方法1：邊界框比例檢測
        min_coords = np.min(points, axis=0)
        max_coords = np.max(points, axis=0)
        
        width = max_coords[0] - min_coords[0]
        height = max_coords[1] - min_coords[1]
        
        actual_ratio = width / height
        target_ratio = self.grid_cols / self.grid_rows
        
        # 如果比例接近，不需要旋轉
        ratio_diff = abs(actual_ratio - target_ratio) / target_ratio
        if ratio_diff < 0.2:  # 20%以內認為接近
            return 0.0, "boundary_ratio_match"
        
        # 方法2：基於聚類的方向檢測
        try:
            n_clusters = min(8, len(points) // 15)  # 適中的聚類數
            if n_clusters < 2:
                return 0.0, "insufficient_clusters"
            
            kmeans = KMeans(n_clusters=n_clusters, random_state=42)
            cluster_labels = kmeans.fit_predict(points)
            
            # 獲取聚類中心
            centers = []
            for i in range(n_clusters):
                cluster_points = points[cluster_labels == i]
                if len(cluster_points) > 0:
                    centers.append(np.mean(cluster_points, axis=0))
            
            if len(centers) < 2:
                return 0.0, "insufficient_cluster_centers"
            
            centers = np.array(centers)
            
            # 基於聚類中心計算主方向
            pca = PCA(n_components=2)
            pca.fit(centers)
            angle = np.arctan2(pca.components_[0][1], pca.components_[0][0])
            
            # 限制角度範圍
            max_angle = np.radians(max_angle_degrees)
            if abs(angle) > max_angle:
                angle = np.sign(angle) * max_angle
                return angle, "angle_limited"
            else:
                return angle, "pca_detected"
                
        except Exception as e:
            print(f"聚類檢測失敗: {e}")
            return 0.0, "clustering_failed"
    
    def establish_flexible_grid_coordinate_system(self, points, max_angle_degrees=30, force_angle=None):
        """建立靈活的網格座標系"""
        if len(points) < 4:
            return None, None, None, "insufficient_points"
        
        # 如果指定了強制角度，直接使用
        if force_angle is not None:
            angle = np.radians(force_angle)
            method = "forced_angle"
        else:
            # 檢測網格方向
            angle, method = self.detect_orientation_with_tolerance(points, max_angle_degrees)
        
        # 計算邊界
        min_coords = np.min(points, axis=0)
        max_coords = np.max(points, axis=0)
        
        # 計算網格間距
        x_range = max_coords[0] - min_coords[0]
        y_range = max_coords[1] - min_coords[1]
        
        # 如果角度不為0，調整間距計算
        if abs(angle) > 1e-6:
            # 旋轉點雲到主方向
            center = np.mean(points, axis=0)
            cos_a, sin_a = np.cos(angle), np.sin(angle)
            rotation_matrix = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
            
            centered_points = points - center
            rotated_points = centered_points @ rotation_matrix.T
            
            # 基於旋轉後的點雲計算間距
            rotated_min = np.min(rotated_points, axis=0)
            rotated_max = np.max(rotated_points, axis=0)
            
            x_range = rotated_max[0] - rotated_min[0]
            y_range = rotated_max[1] - rotated_min[1]
        
        x_spacing = x_range / (self.grid_cols - 1)
        y_spacing = y_range / (self.grid_rows - 1)
        
        # 設定網格原點
        self.grid_origin = min_coords
        self.grid_spacing = (x_spacing, y_spacing)
        self.grid_angle = angle
        
        print(f"靈活網格座標系建立 ({method}):")
        print(f"  原點: {self.grid_origin}")
        print(f"  間距: {self.grid_spacing}")
        print(f"  旋轉角度: {np.degrees(self.grid_angle):.2f}°")
        print(f"  檢測方法: {method}")
        
        return self.grid_origin, self.grid_spacing, self.grid_angle, method
    
    def generate_ideal_grid_points(self, origin, spacing, angle, rows, cols):
        """生成理想網格點"""
        # 生成基礎網格點
        x_coords = np.linspace(origin[0], origin[0] + (cols-1) * spacing[0], cols)
        y_coords = np.linspace(origin[1], origin[1] + (rows-1) * spacing[1], rows)
        
        # 創建網格
        X, Y = np.meshgrid(x_coords, y_coords)
        grid_points = np.column_stack([X.ravel(), Y.ravel()])
        
        # 如果角度不為0，則旋轉網格點
        if abs(angle) > 1e-6:
            center = origin
            cos_a, sin_a = np.cos(angle), np.sin(angle)
            rotation_matrix = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
            
            # 平移到原點，旋轉，再平移回去
            centered_points = grid_points - center
            rotated_points = centered_points @ rotation_matrix.T
            grid_points = rotated_points + center
        
        return grid_points
    
    def evaluate_grid_alignment_quality(self, points, origin, spacing, angle):
        """評估網格對齊品質"""
        if origin is None:
            return float('inf'), 0, 0
        
        # 生成理想網格點
        ideal_grid_points = self.generate_ideal_grid_points(origin, spacing, angle, self.grid_rows, self.grid_cols)
        
        # 計算每個實際點到最近網格點的距離
        tree = cKDTree(ideal_grid_points)
        distances, _ = tree.query(points, k=1)
        
        # 計算品質指標
        mean_distance = np.mean(distances)
        std_distance = np.std(distances)
        
        # 計算覆蓋率（距離在合理範圍內的點）
        threshold = min(spacing) * 0.5
        coverage = np.sum(distances <= threshold) / len(points) * 100
        
        return mean_distance, std_distance, coverage

def test_flexible_grid_alignment():
    """測試靈活的網格對齊方法"""
    print("=== 測試靈活的網格對齊方法 ===")
    
    # 載入數據
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_DIR = os.path.join(BASE_DIR, "data")
    PAD_CSV = os.path.join(DATA_DIR, "PAD.csv")
    PIG_CSV = os.path.join(DATA_DIR, "PIG.csv")
    
    pad_df = pd.read_csv(PAD_CSV)
    pig_df = pd.read_csv(PIG_CSV)
    
    pad_points = pad_df[["ROI_X", "ROI_Y"]].to_numpy(float)
    pig_points = pig_df[["ROI_X", "ROI_Y"]].to_numpy(float)
    
    # 分離下集群
    from lower_cluster_grid_aligner import LowerClusterGridAligner
    aligner = LowerClusterGridAligner(pad_points, pig_points, grid_rows=30, grid_cols=50)
    pad_lower = aligner.pad_lower
    pig_lower = aligner.pig_lower
    
    print(f"下集群分離完成 - PAD: {len(pad_lower)}點, PIG: {len(pig_lower)}點")
    
    # 測試不同的最大角度限制
    max_angles = [0, 15, 30, 45]  # 0度、15度、30度、45度
    
    # 創建比較圖
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    
    # 處理PAD下集群
    if len(pad_lower) >= 4:
        print("\n--- 處理PAD下集群 ---")
        
        for i, max_angle in enumerate(max_angles):
            aligner_flexible = FlexibleGridAligner(pad_lower, 30, 50)
            # 強制使用指定的角度來建立網格
            origin, spacing, angle, method = aligner_flexible.establish_flexible_grid_coordinate_system(
                pad_lower, max_angle, force_angle=max_angle
            )
            
            if origin is not None:
                # 生成理想網格點
                ideal_grid_points = aligner_flexible.generate_ideal_grid_points(origin, spacing, angle, 30, 50)
                
                # 評估品質
                mean_dist, std_dist, coverage = aligner_flexible.evaluate_grid_alignment_quality(
                    pad_lower, origin, spacing, angle
                )
                
                print(f"  最大角度{max_angle}°: 角度={np.degrees(angle):.2f}°, 覆蓋率={coverage:.1f}%, 方法={method}")
                
                # 繪製結果
                ax = axes[0, i]
                ax.scatter(pad_points[:, 0], pad_points[:, 1], s=4, alpha=0.1, c='lightgray')
                ax.scatter(pad_lower[:, 0], pad_lower[:, 1], s=12, alpha=0.8, c='blue', label='PAD下集群')
                ax.scatter(ideal_grid_points[:, 0], ideal_grid_points[:, 1], s=20, marker='x', c='red', alpha=0.7, label='理想網格')
                
                # 標記網格邊界
                if len(ideal_grid_points) > 0:
                    min_x, min_y = np.min(ideal_grid_points, axis=0)
                    max_x, max_y = np.max(ideal_grid_points, axis=0)
                    corners = np.array([
                        [min_x, min_y], [max_x, min_y],
                        [max_x, max_y], [min_x, max_y], [min_x, min_y]
                    ])
                    ax.plot(corners[:, 0], corners[:, 1], 'r--', linewidth=1, alpha=0.8)
                
                ax.set_title(f'PAD - 最大{max_angle}°\n角度: {np.degrees(angle):.1f}°, 覆蓋率: {coverage:.1f}%')
                ax.legend(fontsize=8)
                ax.grid(True, alpha=0.3)
                ax.set_aspect('equal')
    
    # 處理PIG下集群
    if len(pig_lower) >= 4:
        print("\n--- 處理PIG下集群 ---")
        
        for i, max_angle in enumerate(max_angles):
            aligner_flexible = FlexibleGridAligner(pig_lower, 30, 50)
            # 強制使用指定的角度來建立網格
            origin, spacing, angle, method = aligner_flexible.establish_flexible_grid_coordinate_system(
                pig_lower, max_angle, force_angle=max_angle
            )
            
            if origin is not None:
                # 生成理想網格點
                ideal_grid_points = aligner_flexible.generate_ideal_grid_points(origin, spacing, angle, 30, 50)
                
                # 評估品質
                mean_dist, std_dist, coverage = aligner_flexible.evaluate_grid_alignment_quality(
                    pig_lower, origin, spacing, angle
                )
                
                print(f"  最大角度{max_angle}°: 角度={np.degrees(angle):.2f}°, 覆蓋率={coverage:.1f}%, 方法={method}")
                
                # 繪製結果
                ax = axes[1, i]
                ax.scatter(pig_points[:, 0], pig_points[:, 1], s=4, alpha=0.1, c='lightgray')
                ax.scatter(pig_lower[:, 0], pig_lower[:, 1], s=12, alpha=0.8, c='green', label='PIG下集群')
                ax.scatter(ideal_grid_points[:, 0], ideal_grid_points[:, 1], s=20, marker='x', c='red', alpha=0.7, label='理想網格')
                
                # 標記網格邊界
                if len(ideal_grid_points) > 0:
                    min_x, min_y = np.min(ideal_grid_points, axis=0)
                    max_x, max_y = np.max(ideal_grid_points, axis=0)
                    corners = np.array([
                        [min_x, min_y], [max_x, min_y],
                        [max_x, max_y], [min_x, max_y], [min_x, min_y]
                    ])
                    ax.plot(corners[:, 0], corners[:, 1], 'r--', linewidth=1, alpha=0.8)
                
                ax.set_title(f'PIG - 最大{max_angle}°\n角度: {np.degrees(angle):.1f}°, 覆蓋率: {coverage:.1f}%')
                ax.legend(fontsize=8)
                ax.grid(True, alpha=0.3)
                ax.set_aspect('equal')
    
    plt.tight_layout()
    
    # 保存圖片
    save_path = os.path.join(BASE_DIR, 'flexible_grid_alignment_comparison.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n靈活網格對齊比較圖已保存: {save_path}")
    plt.show()

if __name__ == "__main__":
    test_flexible_grid_alignment()

