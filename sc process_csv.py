import pandas as pd
import os
import glob

def process_csv_files():
    """
    合併sc_input目錄中的數據文件
    根據後綴(pad/pig)和匹配的image_name/Filename進行合併
    """
    
    # 定義輸入目錄
    input_dir = "sc_input"
    
    # 檢查輸入目錄是否存在
    if not os.path.exists(input_dir):
        print(f"錯誤：輸入目錄 {input_dir} 不存在")
        return
    
    # 處理pad和pig兩種後綴
    suffixes = ['pad', 'pig']
    
    for suffix in suffixes:
        print(f"\n處理 {suffix} 數據...")
        
        # 構建文件路徑
        roi_file = os.path.join(input_dir, f"roi_{suffix}.csv")
        ai_file = os.path.join(input_dir, f"ai_{suffix}.csv")
        size_file = os.path.join(input_dir, f"size_{suffix}.csv")
        
        # 檢查必要文件是否存在
        if not os.path.exists(roi_file):
            print(f"警告：{roi_file} 不存在，跳過 {suffix}")
            continue
            
        if not os.path.exists(ai_file):
            print(f"警告：{ai_file} 不存在，跳過 {suffix}")
            continue
        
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
        
        # 保存結果到sc_output目錄
        output_dir = "sc_output"
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        output_file = os.path.join(output_dir, f"summary_{suffix}.csv")
        merged_df.to_csv(output_file, index=False)
        
        print(f"已生成 {output_file}")
        print(f"合併後數據行數：{len(merged_df)}")
        print(f"欄位：{list(merged_df.columns)}")
        
        # 顯示前幾行數據作為檢查
        print(f"\n前5行數據預覽：")
        print(merged_df.head())
        print("-" * 50)

def main():
    """
    主函數
    """
    print("開始處理CSV文件合併...")
    print("=" * 50)
    
    try:
        process_csv_files()
        print("\n處理完成！")
    except Exception as e:
        print(f"處理過程中發生錯誤：{str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
