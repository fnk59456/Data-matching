#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
缺陷編碼工具
基於merged_union.csv的ROI_X和ROI_Y進行行列化，並根據屬性給予defect code
"""

import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button
import tkinter as tk
from tkinter import filedialog, messagebox

class DefectCodingTool:
    def __init__(self):
        self.df = None
        self.origin_x = None
        self.origin_y = None
        self.grid_size = 100  # 預設網格大小
        self.defect_rules = {}
        self.output_dir = "defect_output"
        
        # 創建輸出目錄
        os.makedirs(self.output_dir, exist_ok=True)
        
        # 載入預設規則
        self.load_default_rules()
    
    def load_default_rules(self):
        """載入預設的缺陷判定規則"""
        self.defect_rules = {
            "point_status_rules": {
                "hit": 1,
                "Only PAD": 2,
                "Only PIG": 3
            },
            "ai_classification_rules": {
                "PR": {"threshold": 1, "defect_code": 99},
                "AL": {"threshold": 1, "defect_code": 99},
                "CRACK": {"threshold": 1, "defect_code": 99},
                "DICING OK": {"threshold": 1, "defect_code": 99},
                "CHIPPING": {"threshold": 1, "defect_code": 99},
                "RESIDUAL": {"threshold": 1, "defect_code": 99},
                "PIG_CRACK": {"threshold": 1, "defect_code": 99}
            },
            "size_rules": {
                "width": {"min": 700, "max": 750, "defect_code": 50},
                "height": {"min": 700, "max": 750, "defect_code": 50},
                "angle": {"min": -1, "max": 1, "defect_code": 50}
            }
        }
    
    def load_csv(self, csv_path):
        """載入merged_union.csv檔案"""
        try:
            self.df = pd.read_csv(csv_path)
            print(f"✅ 成功載入 {csv_path}")
            print(f"數據行數: {len(self.df)}")
            print(f"欄位: {list(self.df.columns)}")
            return True
        except Exception as e:
            print(f"❌ 載入CSV失敗: {e}")
            return False
    
    def select_origin(self):
        """讓使用者選擇原點"""
        if self.df is None:
            print("❌ 請先載入CSV檔案")
            return False
        
        # 創建圖形界面讓使用者選擇原點
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # 繪製所有點
        scatter = ax.scatter(self.df['ROI_X'], self.df['ROI_Y'], 
                           c='blue', alpha=0.6, s=20, label='ROI Points')
        
        ax.set_xlabel('ROI_X')
        ax.set_ylabel('ROI_Y')
        ax.set_title('選擇原點 (0,0) - 點擊圖上任意位置')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 添加說明文字
        fig.text(0.5, 0.02, '點擊圖上任意位置選擇原點，然後關閉視窗', 
                ha='center', fontsize=10)
        
        def on_click(event):
            if event.inaxes == ax and event.button == 1:
                self.origin_x = event.xdata
                self.origin_y = event.ydata
                print(f"✅ 已選擇原點: ({self.origin_x:.1f}, {self.origin_y:.1f})")
                plt.close()
        
        fig.canvas.mpl_connect('button_press_event', on_click)
        plt.show()
        
        return self.origin_x is not None and self.origin_y is not None
    
    def calculate_grid_coordinates(self):
        """計算網格座標"""
        if self.origin_x is None or self.origin_y is None:
            print("❌ 請先選擇原點")
            return False
        
        # 計算相對座標
        self.df['relative_x'] = self.df['ROI_X'] - self.origin_x
        self.df['relative_y'] = self.df['ROI_Y'] - self.origin_y
        
        # 計算行列
        self.df['row'] = np.round(self.df['relative_y'] / self.grid_size).astype(int)
        self.df['col'] = np.round(self.df['relative_x'] / self.grid_size).astype(int)
        
        print(f"✅ 已計算網格座標")
        print(f"網格大小: {self.grid_size}")
        print(f"行列範圍: row({self.df['row'].min()}~{self.df['row'].max()}), col({self.df['col'].min()}~{self.df['col'].max()})")
        
        return True
    
    def assign_defect_codes(self):
        """分配缺陷編碼"""
        if self.df is None:
            print("❌ 請先載入數據")
            return False
        
        # 初始化缺陷編碼
        self.df['defect_code'] = 0
        
        # 1. 根據point_status分配編碼
        for status, code in self.defect_rules['point_status_rules'].items():
            mask = self.df['point_status'] == status
            self.df.loc[mask, 'defect_code'] = code
            print(f"✅ {status}: {mask.sum()} 個點分配編碼 {code}")
        
        # 2. 根據AI分類分配編碼
        for ai_col, rule in self.defect_rules['ai_classification_rules'].items():
            if ai_col in self.df.columns:
                mask = self.df[ai_col] >= rule['threshold']
                self.df.loc[mask, 'defect_code'] = rule['defect_code']
                print(f"✅ {ai_col} >= {rule['threshold']}: {mask.sum()} 個點分配編碼 {rule['defect_code']}")
        
        # 3. 根據尺寸分配編碼
        for size_col, rule in self.defect_rules['size_rules'].items():
            if size_col in self.df.columns:
                mask = (self.df[size_col] < rule['min']) | (self.df[size_col] > rule['max'])
                self.df.loc[mask, 'defect_code'] = rule['defect_code']
                print(f"✅ {size_col} 超出範圍: {mask.sum()} 個點分配編碼 {rule['defect_code']}")
        
        return True
    
    def create_defect_grid(self):
        """創建缺陷網格"""
        if 'defect_code' not in self.df.columns:
            print("❌ 請先分配缺陷編碼")
            return None
        
        # 創建網格
        min_row, max_row = self.df['row'].min(), self.df['row'].max()
        min_col, max_col = self.df['col'].min(), self.df['col'].max()
        
        # 初始化網格
        grid = np.zeros((max_row - min_row + 1, max_col - min_col + 1), dtype=int)
        
        # 填充網格
        for _, row in self.df.iterrows():
            grid_row = row['row'] - min_row
            grid_col = row['col'] - min_col
            grid[grid_row, grid_col] = row['defect_code']
        
        return grid, min_row, min_col
    
    def save_results(self):
        """保存結果"""
        if self.df is None:
            print("❌ 沒有數據可保存")
            return False
        
        # 保存詳細結果
        output_file = os.path.join(self.output_dir, "defect_coding_results.csv")
        self.df.to_csv(output_file, index=False, encoding="utf-8-sig")
        print(f"✅ 詳細結果已保存: {output_file}")
        
        # 保存網格結果
        grid, min_row, min_col = self.create_defect_grid()
        if grid is not None:
            grid_file = os.path.join(self.output_dir, "defect_grid.csv")
            pd.DataFrame(grid).to_csv(grid_file, index=False, header=False)
            print(f"✅ 網格結果已保存: {grid_file}")
            
            # 保存網格信息
            grid_info = {
                "grid_size": self.grid_size,
                "origin": {"x": self.origin_x, "y": self.origin_y},
                "grid_range": {
                    "min_row": int(min_row),
                    "max_row": int(min_row + grid.shape[0] - 1),
                    "min_col": int(min_col),
                    "max_col": int(min_col + grid.shape[1] - 1)
                },
                "defect_codes": {
                    "0": "正常",
                    "1": "匹配點",
                    "2": "僅PAD",
                    "3": "僅PIG",
                    "50": "尺寸異常",
                    "99": "AI分類異常"
                }
            }
            
            info_file = os.path.join(self.output_dir, "grid_info.json")
            with open(info_file, 'w', encoding='utf-8') as f:
                json.dump(grid_info, f, ensure_ascii=False, indent=2)
            print(f"✅ 網格信息已保存: {info_file}")
        
        # 保存規則
        rules_file = os.path.join(self.output_dir, "defect_rules.json")
        with open(rules_file, 'w', encoding='utf-8') as f:
            json.dump(self.defect_rules, f, ensure_ascii=False, indent=2)
        print(f"✅ 缺陷規則已保存: {rules_file}")
        
        return True
    
    def visualize_results(self):
        """可視化結果"""
        if self.df is None:
            print("❌ 沒有數據可視化")
            return
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # 左圖：原始點雲
        scatter1 = ax1.scatter(self.df['ROI_X'], self.df['ROI_Y'], 
                              c=self.df['point_status'].map({'hit': 'green', 'Only PAD': 'orange', 'Only PIG': 'blue'}),
                              alpha=0.6, s=20)
        ax1.scatter(self.origin_x, self.origin_y, c='red', s=100, marker='x', linewidths=3, label='Origin')
        ax1.set_xlabel('ROI_X')
        ax1.set_ylabel('ROI_Y')
        ax1.set_title('原始點雲 (原點標記為紅色X)')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 右圖：缺陷網格
        grid, min_row, min_col = self.create_defect_grid()
        if grid is not None:
            im = ax2.imshow(grid, cmap='viridis', aspect='equal')
            ax2.set_xlabel('Column')
            ax2.set_ylabel('Row')
            ax2.set_title('缺陷網格')
            plt.colorbar(im, ax=ax2, label='Defect Code')
        
        plt.tight_layout()
        plt.show()
    
    def run(self):
        """運行主程序"""
        print("=== 缺陷編碼工具 ===")
        
        # 1. 載入CSV
        csv_path = input("請輸入merged_union.csv檔案路徑 (或按Enter使用預設): ").strip()
        if not csv_path:
            csv_path = "out_gui_align_split/merged_union.csv"
        
        if not self.load_csv(csv_path):
            return
        
        # 2. 選擇原點
        print("\n請在圖上選擇原點...")
        if not self.select_origin():
            print("❌ 未選擇原點，程序結束")
            return
        
        # 3. 設置網格大小
        try:
            grid_size_input = input(f"請輸入網格大小 (預設: {self.grid_size}): ").strip()
            if grid_size_input:
                self.grid_size = float(grid_size_input)
        except ValueError:
            print("使用預設網格大小")
        
        # 4. 計算網格座標
        if not self.calculate_grid_coordinates():
            return
        
        # 5. 分配缺陷編碼
        if not self.assign_defect_codes():
            return
        
        # 6. 保存結果
        if not self.save_results():
            return
        
        # 7. 可視化結果
        print("\n顯示結果...")
        self.visualize_results()
        
        print("\n✅ 缺陷編碼完成！")

def main():
    """主函數"""
    tool = DefectCodingTool()
    tool.run()

if __name__ == "__main__":
    main()



