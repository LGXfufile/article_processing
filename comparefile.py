import pandas as pd
from datetime import datetime
import os


def compare_excel_files(file1_path, file2_path):
    """
    比较两个Excel文件，找出第五列值不同的行
    """
    try:
        # 读取两个Excel文件
        print(f"正在读取文件1: {file1_path}")
        df1 = pd.read_excel(file1_path, header=None)
        print(f"正在读取文件2: {file2_path}")
        df2 = pd.read_excel(file2_path, header=None)

        # 检查文件是否有足够的列
        if df1.shape[1] < 5 or df2.shape[1] < 5:
            print("错误：文件至少需要5列")
            return None

        print(f"文件1行数: {len(df1)}，列数: {df1.shape[1]}")
        print(f"文件2行数: {len(df2)}，列数: {df2.shape[1]}")

        # 设置第一列为索引
        df1_keyed = df1.set_index(0)
        df2_keyed = df2.set_index(0)

        # 找出两个文件中都存在的key
        common_keys = df1_keyed.index.intersection(df2_keyed.index)
        print(f"共同的key数量: {len(common_keys)}")

        # 找出第五列值不同的行
        diff_rows = []

        for key in common_keys:
            value1 = df1_keyed.loc[key, 4]  # 文件1的第五列（索引4）
            value2 = df2_keyed.loc[key, 4]  # 文件2的第五列（索引4）

            # 比较两个值（考虑NaN情况）
            if pd.isna(value1) and pd.isna(value2):
                # 两个都是NaN，视为相同
                continue
            elif pd.isna(value1) or pd.isna(value2):
                # 一个NaN一个非NaN，视为不同
                diff_rows.append({
                    'key': key,
                    'row_data': df1.loc[df1[0] == key].iloc[0],  # 文件1的完整行
                    'file1_value': value1,
                    'file2_value': value2
                })
            elif str(value1).strip() != str(value2).strip():
                # 字符串比较，去除首尾空格
                diff_rows.append({
                    'key': key,
                    'row_data': df1.loc[df1[0] == key].iloc[0],  # 文件1的完整行
                    'file1_value': value1,
                    'file2_value': value2
                })

        print(f"找到 {len(diff_rows)} 行数据有差异")

        if len(diff_rows) == 0:
            print("两个文件的第五列值完全相同，无需输出文件")
            return None

        # 创建结果DataFrame
        result_data = []

        for row in diff_rows:
            row_data = row['row_data']
            # 提取前四列
            col0 = row_data[0] if 0 in row_data.index else ''
            col1 = row_data[1] if 1 in row_data.index else ''
            col2 = row_data[2] if 2 in row_data.index else ''
            col3 = row_data[3] if 3 in row_data.index else ''
            col4 = row['file1_value']  # 文件1的第五列
            col5 = row['file2_value']  # 文件2的第五列

            result_data.append([col0, col1, col2, col3, col4, col5])

        # 创建结果DataFrame
        result_df = pd.DataFrame(result_data, columns=[
            '第一列(key)', '第二列', '第三列', '第四列',
            '文件1_第五列', '文件2_第五列'
        ])

        # 生成时间戳
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # 生成输出文件名
        file1_name = os.path.splitext(os.path.basename(file1_path))[0]
        file2_name = os.path.splitext(os.path.basename(file2_path))[0]
        output_filename = f"{file1_name}_vs_{file2_name}_差异结果_{timestamp}.xlsx"

        # 获取输出目录（使用第一个文件的目录）
        output_dir = os.path.dirname(file1_path)
        output_path = os.path.join(output_dir, output_filename)

        # 保存结果到Excel
        result_df.to_excel(output_path, index=False)

        print(f"差异结果已保存为: {output_path}")

        # 显示前几行差异示例
        print("\n差异示例（前5行）：")
        print("-" * 80)
        for i, row in enumerate(result_df.head().itertuples()):
            print(f"行{i + 1}: key={row[1]}, 文件1值='{row[5]}', 文件2值='{row[6]}'")

        return output_path

    except FileNotFoundError as e:
        print(f"文件未找到: {e}")
        return None
    except Exception as e:
        print(f"处理文件时出错: {e}")
        return None


def main():
    """
    主函数
    """
    print("=== Excel文件差异比较工具 ===")
    print("功能：比较两个Excel文件的第五列，输出差异行")

    # 文件路径（可以根据需要修改）
    file1_path = "/Users/guangxin/PycharmProjects/pythonProject1/miemie1_1_分析结果_20260118_143948.xlsx"
    file2_path = "/Users/guangxin/PycharmProjects/pythonProject1/miemie1_1_通义千问分析结果_20260118_144950.xlsx"

    # # 或者让用户输入文件路径
    # use_predefined = input("使用预定义文件路径？(y/n): ").strip().lower()
    #
    # if use_predefined != 'y':
    #     file1_path = input("请输入第一个Excel文件路径: ").strip()
    #     file2_path = input("请输入第二个Excel文件路径: ").strip()

    # 检查文件是否存在
    if not os.path.exists(file1_path):
        print(f"错误：文件1不存在 - {file1_path}")
        return

    if not os.path.exists(file2_path):
        print(f"错误：文件2不存在 - {file2_path}")
        return

    print(f"文件1: {file1_path}")
    print(f"文件2: {file2_path}")

    # 比较文件
    result_file = compare_excel_files(file1_path, file2_path)

    if result_file:
        print(f"\n比较完成！差异结果已保存。")
        print(f"输出文件: {result_file}")
        print("\n文件结构：")
        print("  第1-4列：原始数据（两个文件相同）")
        print("  第5列：文件1的第五列")
        print("  第6列：文件2的第五列")
    else:
        print("\n比较完成，但未发现差异或发生错误。")


if __name__ == "__main__":
    # 检查依赖库
    try:
        import pandas as pd
    except ImportError as e:
        print(f"缺少必要的库，请安装: pip install pandas openpyxl")
        exit(1)

    main()
