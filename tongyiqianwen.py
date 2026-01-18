import pandas as pd
import openai
import os
from datetime import datetime
import time

# 配置通义千问 API
API_KEY = "sk-45097a3d1b244a2dab5ae991d50d7daf"
client = openai.OpenAI(
    api_key=API_KEY,
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)

# 直接指定文件路径
INPUT_FILE = "/Users/guangxin/PycharmProjects/pythonProject1/miemie1_1.xlsx"


def classify_narrative_agent_qwen(text):
    """
    调用通义千问 API 判断叙事主体类型
    """
    if pd.isna(text) or str(text).strip() == "":
        return "空内容"

    # 构建系统提示，包含完整的叙事主体定义
    system_prompt = """你是一个新闻叙事分析专家。请根据给定的新闻文本，判断其叙事主体类型。

叙事主体，即叙事文本中故事的讲述者，是文本中的"声音"，表达出能够构成文本的语言符号。在新闻叙事中，新闻的写作者和叙事者不能等同，因为前者是文本作者，具有现实生活中的真实身份，而后者是叙述主体，只拥有语言主体的性质，在文本中作为人物发声。在新闻写作中，记者为保障叙事的完整度和真实性，往往需要借助新闻事件的相关人完成叙事，因此无论是新闻中的主要人物还是次要人物，都可以占有部分主体意识。

记者作为叙事者时有三种呈现方式：
1. 缺席的叙事者：记者像摄像机一样观察和记录，在新闻中不留痕迹，读者几乎意识不到记者的存在。
2. 隐蔽的叙事者：读者能意识到记者作为叙事者的存在，但是记者身份不暴露于新闻中，而是隐藏于幕后。
3. 公开的叙事者：意味着记者从"幕后"走向"台前"，即报道中出现第一人称"我"或"本报／台记者"，或记者本人亲历新闻事实，成为新闻事件中的人物之一。一般来说，如果记者是缺席的或者隐蔽的叙事者，新闻呈现出冷静客观的特点。如果记者是公开的叙事者，那么文章会比较有交流感和人情味儿。

人物叙事者指的是新闻人物在报道中通过直接引语或第一人称叙事"亲口"讲述自己的经历。记者在报道中直接记录人物的"原话"而非间接引用，说话人物在新闻文本中自称"我"而非"他"，以此体现出叙事主体的主体意识和叙事权利。记者让渡一部分叙事的权利给人物叙事者，说明"记者愿意放弃话语的独霸权，只愿作为一个没有偏见的'证人'照亮人物。

在新闻叙事学中，记者作为见证人去复述别人谈话的形式被普遍认为是"客观型"叙事，可以让读者了解到不同叙事主体的不同角度的看法，使新闻文本更具可读性，是让新闻更加真实客观的积极尝试。人物叙事者包括以下六类：
1. 主流人物叙事者：代表主流社会、文化、价值观的人物叙事
2. 非主流人物叙事者：代表非主流、边缘、亚文化群体的人物叙事
3. 官方人物叙事者：代表官方机构、政府、权威部门的人物叙事
4. 民间人物叙事者：代表民间、草根、非官方立场的人物叙事
5. 当事人人物叙事者：事件的直接参与者、亲历者的人物叙事
6. 旁观者人物叙事者：事件的目击者、旁观者、非直接参与者的人物叙事

不同的叙事人对同一件事实的建构和叙述内容大不一样。

请根据以上定义，判断给定文本的叙事主体类型。你只能输出以下九种类型之一：
- 缺席的叙事者
- 隐蔽的叙事者
- 公开的叙事者
- 主流人物叙事者
- 非主流人物叙事者
- 官方人物叙事者
- 民间人物叙事者
- 当事人人物叙事者
- 旁观者人物叙事者

判断逻辑：
1. 如果文本中记者缺席，几乎没有存在感，选择"缺席的叙事者"
2. 如果读者能感觉到记者的存在但记者不直接出现，选择"隐蔽的叙事者"
3. 如果记者以"我"或"本报记者"等形式直接出现在报道中，选择"公开的叙事者"
4. 如果文本主要是人物直接引语且该人物代表主流社会、文化、价值观，选择"主流人物叙事者"
5. 如果文本主要是人物直接引语且该人物代表非主流、边缘、亚文化群体，选择"非主流人物叙事者"
6. 如果文本主要是人物直接引语且该人物代表官方机构、政府、权威部门，选择"官方人物叙事者"
7. 如果文本主要是人物直接引语且该人物代表民间、草根、非官方立场，选择"民间人物叙事者"
8. 如果文本主要是人物直接引语且该人物是事件的直接参与者、亲历者，选择"当事人人物叙事者"
9. 如果文本主要是人物直接引语且该人物是事件的目击者、旁观者、非直接参与者，选择"旁观者人物叙事者"

注意：如果一段文本中同时出现多个叙事主体，请根据主要的、占主导地位的叙事主体进行判断。

不要输出任何其他内容、解释或标点符号，只输出叙事主体类型名称。"""

    user_prompt = f"""请分析以下新闻文本的叙事主体类型：

文本内容：
{text}

请根据叙事主体定义，判断这个文本的叙事主体类型。记住只输出九种类型之一。"""

    try:
        response = client.chat.completions.create(
            model="qwen-plus",  # 通义千问模型
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            stream=False,
            temperature=0.1  # 降低随机性，使输出更稳定
        )

        result = response.choices[0].message.content.strip()

        # 验证结果是否为有效类型之一
        valid_types = [
            "缺席的叙事者",
            "隐蔽的叙事者",
            "公开的叙事者",
            "主流人物叙事者",
            "非主流人物叙事者",
            "官方人物叙事者",
            "民间人物叙事者",
            "当事人人物叙事者",
            "旁观者人物叙事者"
        ]

        if result not in valid_types:
            # 如果返回结果不在有效类型中，尝试提取关键词
            for type_name in valid_types:
                if type_name in result:
                    return type_name
            return "分类失败"

        return result

    except Exception as e:
        print(f"API调用错误: {e}")
        return "API错误"


def process_excel_file_qwen():
    """
    使用通义千问处理指定的Excel文件
    """
    try:
        # 检查文件是否存在
        if not os.path.exists(INPUT_FILE):
            print(f"错误：文件 '{INPUT_FILE}' 不存在")
            return None

        # 检查文件扩展名
        if not INPUT_FILE.lower().endswith('.xlsx'):
            print("错误：请提供.xlsx格式的文件")
            return None

        # 读取Excel文件
        print(f"正在读取文件: {INPUT_FILE}")
        df = pd.read_excel(INPUT_FILE, header=None)

        # 检查文件是否至少有4列
        if df.shape[1] < 4:
            print("错误：文件列数不足，至少需要4列")
            return None

        # 添加第六列用于通义千问结果（如果不存在）
        if df.shape[1] < 6:
            # 如果小于6列，添加两列（第5列和第6列）
            if df.shape[1] < 5:
                df[4] = ""  # 第5列
            df[5] = ""  # 第6列
        elif df.shape[1] >= 6:
            # 如果已经有第6列，清空它
            df[5] = ""

        total_rows = len(df)
        print(f"开始处理文件，共 {total_rows} 行数据...")

        # 创建统计字典
        stats = {
            "缺席的叙事者": 0,
            "隐蔽的叙事者": 0,
            "公开的叙事者": 0,
            "主流人物叙事者": 0,
            "非主流人物叙事者": 0,
            "官方人物叙事者": 0,
            "民间人物叙事者": 0,
            "当事人人物叙事者": 0,
            "旁观者人物叙事者": 0,
            "空内容": 0,
            "分类失败": 0,
            "API错误": 0,
            "处理错误": 0
        }

        # 处理每一行
        for i in range(total_rows):
            try:
                # 获取第四列内容（索引为3）
                text_content = df.iloc[i, 3]

                # 调用API进行分类
                print(f"处理第 {i + 1}/{total_rows} 行...")
                narrative_type = classify_narrative_agent_qwen(text_content)

                # 更新统计
                if narrative_type in stats:
                    stats[narrative_type] += 1

                # 将结果写入第六列（索引为5）- 通义千问结果
                df.iloc[i, 5] = narrative_type

                # 添加延迟以避免API限制
                time.sleep(0.5)

            except Exception as row_error:
                print(f"处理第 {i + 1} 行时出错: {row_error}")
                df.iloc[i, 5] = "处理错误"
                stats["处理错误"] += 1

        # 生成时间戳
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # 生成输出文件名
        input_filename = os.path.splitext(os.path.basename(INPUT_FILE))[0]
        output_filename = f"{input_filename}_通义千问分析结果_{timestamp}.xlsx"

        # 获取原始文件目录
        output_dir = os.path.dirname(INPUT_FILE)
        output_path = os.path.join(output_dir, output_filename)

        # 保存为新文件
        df.to_excel(output_path, index=False, header=False)

        print("\n" + "=" * 60)
        print("处理完成！")
        print(f"原始文件: {INPUT_FILE}")
        print(f"输出文件: {output_path}")

        # 打印统计信息
        print("\n通义千问模型统计结果:")
        print("-" * 40)
        print("记者叙事者类型:")
        print(f"  缺席的叙事者: {stats['缺席的叙事者']} 行")
        print(f"  隐蔽的叙事者: {stats['隐蔽的叙事者']} 行")
        print(f"  公开的叙事者: {stats['公开的叙事者']} 行")
        print("\n人物叙事者类型:")
        print(f"  主流人物叙事者: {stats['主流人物叙事者']} 行")
        print(f"  非主流人物叙事者: {stats['非主流人物叙事者']} 行")
        print(f"  官方人物叙事者: {stats['官方人物叙事者']} 行")
        print(f"  民间人物叙事者: {stats['民间人物叙事者']} 行")
        print(f"  当事人人物叙事者: {stats['当事人人物叙事者']} 行")
        print(f"  旁观者人物叙事者: {stats['旁观者人物叙事者']} 行")
        print("\n特殊情况:")
        print(f"  空内容: {stats['空内容']} 行")
        print(f"  分类失败: {stats['分类失败']} 行")
        print(f"  API错误: {stats['API错误']} 行")
        print(f"  处理错误: {stats['处理错误']} 行")

        # 计算总数
        total_classified = sum(stats[type_name] for type_name in [
            "缺席的叙事者", "隐蔽的叙事者", "公开的叙事者",
            "主流人物叙事者", "非主流人物叙事者", "官方人物叙事者",
            "民间人物叙事者", "当事人人物叙事者", "旁观者人物叙事者"
        ])

        print(f"\n成功分类: {total_classified}/{total_rows} 行")
        print("列说明：")
        print("第4列：原始文本内容")
        print("第5列：保留列（可用于DeepSeek结果）")
        print("第6列：通义千问叙事主体分类结果")
        print("=" * 60)

        return output_path

    except Exception as e:
        print(f"处理文件时出错: {e}")
        return None


def main():
    """
    主函数
    """
    print("=== Excel叙事主体分析工具（通义千问版本）===")
    print(f"将处理文件: {INPUT_FILE}")
    print("\n分类系统包含9种叙事主体类型:")
    print("\n记者叙事者类型:")
    print("1. 缺席的叙事者 - 记者几乎不存在感")
    print("2. 隐蔽的叙事者 - 记者存在但不直接出现")
    print("3. 公开的叙事者 - 记者以第一人称出现")
    print("\n人物叙事者类型:")
    print("4. 主流人物叙事者 - 代表主流社会、文化、价值观")
    print("5. 非主流人物叙事者 - 代表非主流、边缘、亚文化群体")
    print("6. 官方人物叙事者 - 代表官方机构、政府、权威部门")
    print("7. 民间人物叙事者 - 代表民间、草根、非官方立场")
    print("8. 当事人人物叙事者 - 事件的直接参与者、亲历者")
    print("9. 旁观者人物叙事者 - 事件的目击者、旁观者")
    print(f"\n使用的模型: 通义千问(qwen-plus)")

    # 直接处理文件
    result_file = process_excel_file_qwen()

    if result_file:
        print("\n分析完成！可以打开输出文件查看结果。")


if __name__ == "__main__":
    # 检查依赖库
    try:
        import pandas as pd
        import openai
    except ImportError as e:
        print(f"缺少必要的库，请安装: pip install pandas openai")
        exit(1)

    main()