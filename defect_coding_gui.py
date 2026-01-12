#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
缺陷編碼GUI工具
基於merged_union.csv的ROI_X和ROI_Y進行行列化，並根據屬性給予defect code
"""

import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, TextBox
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

class DefectCodingGUI:
    def __init__(self):
        self.df = None
        self.origin_x = None
        self.origin_y = None
        self.grid_size = 100
        self.defect_rules = {}
        self.output_dir = "defect_output"
        
        # 兩點校水平等相關變數
        self.correction_points = []  # 儲存兩個校正點
        self.correction_angle = 0    # 校正角度
        
        # 創建輸出目錄
        os.makedirs(self.output_dir, exist_ok=True)
        
        # 載入規則（優先載入JSON，否則使用預設）
        self.load_rules()
        
        # 創建GUI
        self.create_gui()
    
    def load_rules(self):
        """載入規則（優先載入JSON，否則使用預設）"""
        # 嘗試載入JSON規則檔案
        json_file = os.path.join(self.output_dir, "defect_rules.json")
        if os.path.exists(json_file):
            try:
                with open(json_file, 'r', encoding='utf-8') as f:
                    self.defect_rules = json.load(f)
                print(f"已載入JSON規則檔案: {json_file}")
                return
            except Exception as e:
                print(f"載入JSON規則失敗: {e}")
        
        # 如果JSON載入失敗，使用預設規則
        self.load_default_rules()
        print("使用預設規則")
    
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
    
    def create_gui(self):
        """創建GUI界面"""
        self.root = tk.Tk()
        self.root.title("缺陷編碼工具")
        self.root.geometry("800x600")
        
        # 創建主框架
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # 檔案選擇
        file_frame = ttk.LabelFrame(main_frame, text="檔案選擇")
        file_frame.pack(fill=tk.X, pady=5)
        
        self.file_path_var = tk.StringVar(value="out_gui_align_split/merged_union.csv")
        ttk.Entry(file_frame, textvariable=self.file_path_var, width=50).pack(side=tk.LEFT, padx=5, pady=5)
        ttk.Button(file_frame, text="瀏覽", command=self.browse_file).pack(side=tk.LEFT, padx=5, pady=5)
        ttk.Button(file_frame, text="載入", command=self.load_csv).pack(side=tk.LEFT, padx=5, pady=5)
        
        # 原點選擇
        origin_frame = ttk.LabelFrame(main_frame, text="原點選擇")
        origin_frame.pack(fill=tk.X, pady=5)
        
        ttk.Button(origin_frame, text="選擇原點", command=self.select_origin).pack(side=tk.LEFT, padx=5, pady=5)
        self.origin_label = ttk.Label(origin_frame, text="未選擇原點")
        self.origin_label.pack(side=tk.LEFT, padx=5, pady=5)
        
        # 網格設置
        grid_frame = ttk.LabelFrame(main_frame, text="網格設置")
        grid_frame.pack(fill=tk.X, pady=5)
        
        ttk.Label(grid_frame, text="網格大小:").pack(side=tk.LEFT, padx=5, pady=5)
        self.grid_size_var = tk.StringVar(value="100")
        ttk.Entry(grid_frame, textvariable=self.grid_size_var, width=10).pack(side=tk.LEFT, padx=5, pady=5)
        
        # 添加兩點校水平等選項
        self.two_point_correction_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(grid_frame, text="兩點校水平等", 
                       variable=self.two_point_correction_var).pack(side=tk.LEFT, padx=10, pady=5)
        
        ttk.Button(grid_frame, text="選擇兩點", 
                  command=self.select_two_points).pack(side=tk.LEFT, padx=5, pady=5)
        
        # 添加垂直翻轉Row座標選項
        self.flip_row_coords_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(grid_frame, text="垂直翻轉Row座標", 
                       variable=self.flip_row_coords_var).pack(side=tk.LEFT, padx=10, pady=5)
        
        # 規則設置
        rules_frame = ttk.LabelFrame(main_frame, text="缺陷規則")
        rules_frame.pack(fill=tk.BOTH, expand=True, pady=5)
        
        # 創建規則表格
        self.create_rules_table(rules_frame)
        
        # 操作按鈕
        button_frame = ttk.Frame(main_frame)
        button_frame.pack(fill=tk.X, pady=5)
        
        ttk.Button(button_frame, text="計算缺陷編碼", command=self.calculate_defects).pack(side=tk.LEFT, padx=5, pady=5)
        ttk.Button(button_frame, text="保存結果", command=self.save_results).pack(side=tk.LEFT, padx=5, pady=5)
        ttk.Button(button_frame, text="可視化", command=self.visualize_results).pack(side=tk.LEFT, padx=5, pady=5)
        
        # 添加規則管理按鈕
        ttk.Button(button_frame, text="載入規則", command=self.load_rules_from_file).pack(side=tk.LEFT, padx=5, pady=5)
        ttk.Button(button_frame, text="保存規則", command=self.save_rules_to_file).pack(side=tk.LEFT, padx=5, pady=5)
        
        # 添加可視化選項
        self.visualization_mode = tk.StringVar(value="scatter")
        ttk.Radiobutton(button_frame, text="散點圖", variable=self.visualization_mode, 
                       value="scatter").pack(side=tk.LEFT, padx=5, pady=5)
        ttk.Radiobutton(button_frame, text="熱力圖", variable=self.visualization_mode, 
                       value="heatmap").pack(side=tk.LEFT, padx=5, pady=5)
        
        ttk.Button(button_frame, text="退出", command=self.root.quit).pack(side=tk.RIGHT, padx=5, pady=5)
        
        # 狀態欄
        self.status_var = tk.StringVar(value="就緒")
        status_bar = ttk.Label(main_frame, textvariable=self.status_var, relief=tk.SUNKEN)
        status_bar.pack(fill=tk.X, pady=5)
    
    def create_rules_table(self, parent):
        """創建規則表格"""
        # 創建Treeview
        columns = ("規則類型", "條件", "編碼")
        self.rules_tree = ttk.Treeview(parent, columns=columns, show="headings", height=10)
        
        # 設置列標題
        for col in columns:
            self.rules_tree.heading(col, text=col)
            self.rules_tree.column(col, width=150)
        
        # 添加滾動條
        scrollbar = ttk.Scrollbar(parent, orient=tk.VERTICAL, command=self.rules_tree.yview)
        self.rules_tree.configure(yscrollcommand=scrollbar.set)
        
        # 布局
        self.rules_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5, pady=5)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y, pady=5)
        
        # 填充規則
        self.update_rules_display()
    
    def update_rules_display(self):
        """更新規則顯示"""
        # 清空現有項目
        for item in self.rules_tree.get_children():
            self.rules_tree.delete(item)
        
        # 添加point_status規則
        for status, code in self.defect_rules['point_status_rules'].items():
            self.rules_tree.insert("", "end", values=("點狀態", f"point_status = {status}", str(code)))
        
        # 添加AI分類規則
        for ai_col, rule in self.defect_rules['ai_classification_rules'].items():
            self.rules_tree.insert("", "end", values=("AI分類", f"{ai_col} >= {rule['threshold']}", str(rule['defect_code'])))
        
        # 添加尺寸規則
        for size_col, rule in self.defect_rules['size_rules'].items():
            self.rules_tree.insert("", "end", values=("尺寸", f"{size_col} 超出範圍", str(rule['defect_code'])))
    
    def browse_file(self):
        """瀏覽檔案"""
        filename = filedialog.askopenfilename(
            title="選擇merged_union.csv檔案",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
        )
        if filename:
            self.file_path_var.set(filename)
    
    def load_csv(self):
        """載入CSV檔案"""
        try:
            file_path = self.file_path_var.get()
            if not file_path:
                messagebox.showerror("錯誤", "請選擇檔案")
                return
            
            self.df = pd.read_csv(file_path)
            self.status_var.set(f"已載入 {len(self.df)} 行數據")
            messagebox.showinfo("成功", f"成功載入 {len(self.df)} 行數據")
        except Exception as e:
            messagebox.showerror("錯誤", f"載入失敗: {e}")
    
    def select_origin(self):
        """選擇原點（選擇最近的数据點作為原點）"""
        if self.df is None:
            messagebox.showerror("錯誤", "請先載入CSV檔案")
            return
        
        # 創建圖形界面
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # 繪製所有點
        scatter = ax.scatter(self.df['ROI_X'], self.df['ROI_Y'], 
                           c='blue', alpha=0.6, s=20, label='ROI Points')
        
        ax.set_xlabel('ROI_X')
        ax.set_ylabel('ROI_Y')
        ax.invert_yaxis()  # 垂直翻轉Y軸
        ax.set_title('Select Origin (0,0) - Click near a data point')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        def on_click(event):
            if event.inaxes == ax and event.button == 1:
                # 獲取點擊位置的數據座標
                click_x = event.xdata
                click_y = event.ydata
                
                if click_x is None or click_y is None:
                    return
                
                # 計算點擊位置到所有數據點的距離
                distances = np.sqrt((self.df['ROI_X'] - click_x)**2 + 
                                  (self.df['ROI_Y'] - click_y)**2)
                
                # 找到最近的数据點索引
                nearest_idx = distances.idxmin()
                nearest_distance = distances[nearest_idx]
                
                # 使用最近数据點的座標作為原點
                self.origin_x = self.df.loc[nearest_idx, 'ROI_X']
                self.origin_y = self.df.loc[nearest_idx, 'ROI_Y']
                
                # 高亮顯示選中的數據點
                ax.scatter(self.origin_x, self.origin_y, 
                          c='red', s=200, marker='x', linewidths=3, 
                          label='Selected Origin', zorder=10)
                ax.text(self.origin_x, self.origin_y, 
                       f' Origin\n({self.origin_x:.1f}, {self.origin_y:.1f})',
                       fontsize=10, color='red', weight='bold',
                       verticalalignment='bottom', horizontalalignment='center')
                plt.draw()
                
                # 更新標籤
                self.origin_label.config(text=f"原點: ({self.origin_x:.1f}, {self.origin_y:.1f}) [距離: {nearest_distance:.1f}]")
                
                print(f"點擊位置: ({click_x:.1f}, {click_y:.1f})")
                print(f"最近數據點索引: {nearest_idx}")
                print(f"選中原點: ({self.origin_x:.1f}, {self.origin_y:.1f})")
                print(f"距離: {nearest_distance:.1f}")
                
                # 延遲關閉，讓用戶看到選中的點
                plt.pause(1.0)
                plt.close()
        
        fig.canvas.mpl_connect('button_press_event', on_click)
        plt.show()
    
    def select_two_points(self):
        """選擇兩個校正點進行校水平等"""
        if self.df is None:
            messagebox.showerror("錯誤", "請先載入CSV檔案")
            return
        
        # 創建圖形界面
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # 繪製所有點
        scatter = ax.scatter(self.df['ROI_X'], self.df['ROI_Y'], 
                           c='blue', alpha=0.6, s=20, label='ROI Points')
        
        ax.set_xlabel('ROI_X')
        ax.set_ylabel('ROI_Y')
        ax.invert_yaxis()  # 垂直翻轉Y軸
        ax.set_title('Select Two Correction Points (should be in same row) - Click two points then close window')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 添加說明文字
        fig.text(0.5, 0.02, 'Please select two points that should be in the same row, program will calculate correction angle', 
                ha='center', fontsize=10)
        
        self.correction_points = []
        
        def on_click(event):
            if event.inaxes == ax and event.button == 1:
                if len(self.correction_points) < 2:
                    self.correction_points.append((event.xdata, event.ydata))
                    # 標記選中的點
                    ax.scatter(event.xdata, event.ydata, c='red', s=100, marker='x', linewidths=3)
                    ax.text(event.xdata, event.ydata, f'點{len(self.correction_points)}', 
                           fontsize=12, color='red', weight='bold')
                    plt.draw()
                    
                    if len(self.correction_points) == 2:
                        # 計算校正角度
                        self.calculate_correction_angle()
                        plt.close()
                else:
                    plt.close()
        
        fig.canvas.mpl_connect('button_press_event', on_click)
        plt.show()
    
    def calculate_correction_angle(self):
        """計算兩點校水平等的角度"""
        if len(self.correction_points) != 2:
            return
        
        p1, p2 = self.correction_points
        
        # 計算兩點連線的角度
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        
        # 計算角度（弧度）
        angle_rad = np.arctan2(dy, dx)
        
        # 轉換為度數
        self.correction_angle = np.degrees(angle_rad)
        
        print(f"校正點1: ({p1[0]:.1f}, {p1[1]:.1f})")
        print(f"校正點2: ({p2[0]:.1f}, {p2[1]:.1f})")
        print(f"計算的校正角度: {self.correction_angle:.2f}度")
        
        self.status_var.set(f"已選擇兩點，校正角度: {self.correction_angle:.2f}度")
    
    def apply_two_point_correction(self):
        """應用兩點校水平等"""
        if not self.two_point_correction_var.get() or len(self.correction_points) != 2:
            return
        
        try:
            # 使用第一個點作為旋轉中心
            center_x, center_y = self.correction_points[0]
            
            # 計算旋轉矩陣
            theta = np.radians(-self.correction_angle)  # 負角度表示反向旋轉
            cos_theta = np.cos(theta)
            sin_theta = np.sin(theta)
            
            # 先平移到原點
            x_centered = self.df['ROI_X'] - center_x
            y_centered = self.df['ROI_Y'] - center_y
            
            # 應用旋轉
            x_rot = x_centered * cos_theta - y_centered * sin_theta
            y_rot = x_centered * sin_theta + y_centered * cos_theta
            
            # 平移回原位置
            self.df['ROI_X'] = x_rot + center_x
            self.df['ROI_Y'] = y_rot + center_y
            
            self.status_var.set(f"已應用兩點校正: {self.correction_angle:.2f}度")
            print(f"已應用兩點校正，角度: {self.correction_angle:.2f}度")
            
        except Exception as e:
            print(f"兩點校正失敗: {e}")
            self.status_var.set("兩點校正失敗")
    
    def calculate_defects(self):
        """計算缺陷編碼"""
        if self.df is None:
            messagebox.showerror("錯誤", "請先載入CSV檔案")
            return
        
        if self.origin_x is None or self.origin_y is None:
            messagebox.showerror("錯誤", "請先選擇原點")
            return
        
        try:
            # 設置網格大小
            self.grid_size = float(self.grid_size_var.get())
            
            # 應用兩點校水平等（如果啟用）
            if self.two_point_correction_var.get():
                self.apply_two_point_correction()
            
            # 計算相對座標
            self.df['relative_x'] = self.df['ROI_X'] - self.origin_x
            self.df['relative_y'] = self.df['ROI_Y'] - self.origin_y
            
            # 計算行列（使用四捨五入，天然的 ±0.5 grid 對稱容差）
            self.df['row'] = np.round(self.df['relative_y'] / self.grid_size).astype(int)
            self.df['col'] = np.round(self.df['relative_x'] / self.grid_size).astype(int)
            
            # 如果啟用垂直翻轉Row座標，則將Row值取負
            if self.flip_row_coords_var.get():
                self.df['row'] = -self.df['row']
            
            # 初始化缺陷編碼
            self.df['defect_code'] = 0
            
            # 分配缺陷編碼
            for status, code in self.defect_rules['point_status_rules'].items():
                mask = self.df['point_status'] == status
                self.df.loc[mask, 'defect_code'] = code
            
            for ai_col, rule in self.defect_rules['ai_classification_rules'].items():
                if ai_col in self.df.columns:
                    # 確保AI分類欄位為數值型別
                    self.df[ai_col] = pd.to_numeric(self.df[ai_col], errors='coerce').fillna(0)
                    mask = self.df[ai_col] >= rule['threshold']
                    self.df.loc[mask, 'defect_code'] = rule['defect_code']
            
            for size_col, rule in self.defect_rules['size_rules'].items():
                if size_col in self.df.columns:
                    # 確保尺寸欄位為數值型別
                    self.df[size_col] = pd.to_numeric(self.df[size_col], errors='coerce').fillna(0)
                    mask = (self.df[size_col] < rule['min']) | (self.df[size_col] > rule['max'])
                    self.df.loc[mask, 'defect_code'] = rule['defect_code']
            
            # 分析網格密度
            self.analyze_grid_density()
            
            self.status_var.set("缺陷編碼計算完成")
            messagebox.showinfo("成功", "缺陷編碼計算完成")
            
        except Exception as e:
            messagebox.showerror("錯誤", f"計算失敗: {e}")
    
    def analyze_grid_density(self):
        """分析網格密度分佈"""
        if 'row' not in self.df.columns or 'col' not in self.df.columns:
            return
        
        # 計算每個網格的點數
        grid_counts = self.df.groupby(['row', 'col']).size().reset_index(name='count')
        
        # 統計信息
        total_points = len(self.df)
        total_grids = len(grid_counts)
        max_density = grid_counts['count'].max()
        min_density = grid_counts['count'].min()
        avg_density = grid_counts['count'].mean()
        
        # 找出空洞區域（密度為0的網格）
        all_combinations = []
        for row in range(self.df['row'].min(), self.df['row'].max() + 1):
            for col in range(self.df['col'].min(), self.df['col'].max() + 1):
                all_combinations.append((row, col))
        
        occupied_grids = set(zip(grid_counts['row'], grid_counts['col']))
        empty_grids = [combo for combo in all_combinations if combo not in occupied_grids]
        
        print(f"網格密度分析:")
        print(f"  總點數: {total_points}")
        print(f"  佔用網格數: {total_grids}")
        print(f"  空洞網格數: {len(empty_grids)}")
        print(f"  最大密度: {max_density}")
        print(f"  最小密度: {min_density}")
        print(f"  平均密度: {avg_density:.2f}")
        
        self.status_var.set(f"網格分析完成: {total_grids}個網格, {len(empty_grids)}個空洞")
    
    def load_rules_from_file(self):
        """從JSON檔案載入規則"""
        filename = filedialog.askopenfilename(
            title="選擇規則檔案",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")]
        )
        if filename:
            try:
                with open(filename, 'r', encoding='utf-8') as f:
                    self.defect_rules = json.load(f)
                
                # 更新規則顯示
                self.update_rules_display()
                self.status_var.set(f"已載入規則: {filename}")
                messagebox.showinfo("成功", f"已載入規則檔案: {filename}")
            except Exception as e:
                messagebox.showerror("錯誤", f"載入規則失敗: {e}")
    
    def save_rules_to_file(self):
        """保存規則到JSON檔案"""
        filename = filedialog.asksaveasfilename(
            title="保存規則檔案",
            defaultextension=".json",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")]
        )
        if filename:
            try:
                with open(filename, 'w', encoding='utf-8') as f:
                    json.dump(self.defect_rules, f, ensure_ascii=False, indent=2)
                
                self.status_var.set(f"已保存規則: {filename}")
                messagebox.showinfo("成功", f"已保存規則檔案: {filename}")
            except Exception as e:
                messagebox.showerror("錯誤", f"保存規則失敗: {e}")
    
    def save_results(self):
        """保存結果"""
        if self.df is None or 'defect_code' not in self.df.columns:
            messagebox.showerror("錯誤", "請先計算缺陷編碼")
            return
        
        try:
            # 重新排列欄位順序，將col放在row之前
            columns = list(self.df.columns)
            if 'col' in columns and 'row' in columns:
                # 找到col和row的位置
                col_idx = columns.index('col')
                row_idx = columns.index('row')
                
                # 交換位置
                columns[col_idx], columns[row_idx] = columns[row_idx], columns[col_idx]
                
                # 重新排列DataFrame
                df_reordered = self.df[columns]
            else:
                df_reordered = self.df
            
            # 保存詳細結果
            output_file = os.path.join(self.output_dir, "defect_coding_results.csv")
            df_reordered.to_csv(output_file, index=False, encoding="utf-8-sig")
            
            # 保存網格結果
            grid, min_row, min_col = self.create_defect_grid()
            if grid is not None:
                grid_file = os.path.join(self.output_dir, "defect_grid.csv")
                pd.DataFrame(grid).to_csv(grid_file, index=False, header=False)
            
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
            
            self.status_var.set("結果已保存")
            messagebox.showinfo("成功", f"結果已保存到 {self.output_dir} 目錄")
            
        except Exception as e:
            messagebox.showerror("錯誤", f"保存失敗: {e}")
    
    def create_defect_grid(self):
        """創建缺陷網格"""
        if 'defect_code' not in self.df.columns:
            return None, None, None
        
        min_row, max_row = self.df['row'].min(), self.df['row'].max()
        min_col, max_col = self.df['col'].min(), self.df['col'].max()
        
        grid = np.zeros((max_row - min_row + 1, max_col - min_col + 1), dtype=int)
        
        for _, row in self.df.iterrows():
            grid_row = row['row'] - min_row
            grid_col = row['col'] - min_col
            grid[grid_row, grid_col] = row['defect_code']
        
        return grid, min_row, min_col
    
    def visualize_results(self):
        """可視化結果"""
        if self.df is None or 'defect_code' not in self.df.columns:
            messagebox.showerror("錯誤", "請先計算缺陷編碼")
            return
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # 左圖：原始點雲
        scatter1 = ax1.scatter(self.df['ROI_X'], self.df['ROI_Y'], 
                              c=self.df['point_status'].map({'hit': 'green', 'Only PAD': 'orange', 'Only PIG': 'blue'}),
                              alpha=0.6, s=20)
        ax1.scatter(self.origin_x, self.origin_y, c='red', s=100, marker='x', linewidths=3, label='Origin')
        ax1.set_xlabel('ROI_X')
        ax1.set_ylabel('ROI_Y')
        ax1.invert_yaxis()  # 垂直翻轉Y軸
        ax1.set_title('Original Point Cloud (Origin marked as red X)')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 右圖：缺陷網格可視化
        if 'row' in self.df.columns and 'col' in self.df.columns:
            if self.visualization_mode.get() == "scatter":
                # 散點圖模式：每個點代表一個網格單元
                scatter2 = ax2.scatter(self.df['col'], self.df['row'], 
                                     c=self.df['defect_code'], 
                                     cmap='viridis', 
                                     s=60,  # 點的大小
                                     alpha=0.8,  # 透明度
                                     edgecolors='black',  # 邊框
                                     linewidth=0.5)  # 邊框寬度
                
                ax2.set_xlabel('Column')
                ax2.set_ylabel('Row')
                ax2.invert_yaxis()  # 垂直翻轉Y軸
                ax2.set_title('Defect Grid Scatter Plot')
                ax2.grid(True, alpha=0.3)
                
                # 添加顏色條
                plt.colorbar(scatter2, ax=ax2, label='Defect Code')
                
                # 設置軸的範圍，讓點之間有間距
                if len(self.df) > 0:
                    # 添加邊距讓點更分離
                    ax2.set_xlim(self.df['col'].min() - 0.5, self.df['col'].max() + 0.5)
                    ax2.set_ylim(self.df['row'].min() - 0.5, self.df['row'].max() + 0.5)
                    
            else:  # heatmap模式
                # 熱力圖模式：傳統的網格熱力圖
                grid, min_row, min_col = self.create_defect_grid()
                if grid is not None:
                    im = ax2.imshow(grid, cmap='viridis', aspect='equal')
                    ax2.set_xlabel('Column')
                    ax2.set_ylabel('Row')
                    ax2.invert_yaxis()  # 垂直翻轉Y軸
                    ax2.set_title('Defect Grid Heatmap')
                    plt.colorbar(im, ax=ax2, label='Defect Code')
        else:
            ax2.set_xlabel('Column')
            ax2.set_ylabel('Row')
            ax2.invert_yaxis()  # 垂直翻轉Y軸
            ax2.text(0.5, 0.5, 'Please calculate defect codes first', 
                    ha='center', va='center', transform=ax2.transAxes)
            ax2.set_title('Defect Grid Visualization')
        
        plt.tight_layout()
        plt.show()
    
    def run(self):
        """運行GUI"""
        self.root.mainloop()

def main():
    """主函數"""
    app = DefectCodingGUI()
    app.run()

if __name__ == "__main__":
    main()



