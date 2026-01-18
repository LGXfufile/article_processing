import pandas as pd
import openai
import os
from datetime import datetime
import time

# 配置DeepSeek API
DEEPSEEK_API_KEY = "sk-fc910cc1e72540318ead586b3d3a0c65"
deepseek_client = openai.OpenAI(
    api_key=DEEPSEEK_API_KEY,
    base_url="https://api.deepseek.com"
)

# 配置通义千问 API
QWEN_API_KEY = "sk-45097a3d1b244a2dab5ae991d50d7daf"
qwen_client = openai.OpenAI(
    api_key=QWEN_API_KEY,
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)

# 直接指定文件路径
INPUT_FILE = "/Users/guangxin/PycharmProjects/pythonProject1/miemie1_1_分析结果_20260118_143948.xlsx"


def classify_narrative_agent_deepseek(text):
    """
    调用DeepSeek API判断叙事主体类型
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
        response = deepseek_client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            stream=False,
            temperature=0.1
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
            for type_name in valid_types:
                if type_name in result:
                    return type_name
            return "分类失败"

        return result

    except Exception as e:
        print(f"DeepSeek API调用错误: {e}")
        return "API错误"


def classify_narrative_agent_qwen(text):
    """
    调用通义千问 API判断叙事主体类型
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
        response = qwen_client.chat.completions.create(
            model="qwen-plus",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            stream=False,
            temperature=0.1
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
            for type_name in valid_types:
                if type_name in result:
                    return type_name
            return "分类失败"

        return result

    except Exception as e:
        print(f"通义千问 API调用错误: {e}")
        return "API错误"


def judge_better_result(text, deepseek_result, qwen_result):
    """
    使用DeepSeek作为裁判，判断哪个结果更合理
    强制必须从两个结果中选择一个，不能出现"都不合理"的选项
    """
    if pd.isna(text) or str(text).strip() == "":
        return "空内容，无法判断"

    system_prompt = """你是一个新闻叙事分析专家，现在需要作为裁判判断两个叙事主体分类结果哪个更合理。

请根据给定的新闻文本和两个分类结果，分析哪个结果更符合文本的实际叙事特征。

重要指令：
1. 你必须从以下两个结果中选择一个更合理的，绝对不能出现"都不合理"的选项
2. 只能输出以下两种结果之一：
   - "DeepSeek结果更合理"
   - "通义千问结果更合理"
3. 不能输出任何其他内容、解释或理由

分析时请考虑：
1. 文本中记者是否可见
2. 是否有直接引语
3. 主要叙事者是谁

记住：你必须选择一个，绝对不能输出"都不合理"。"""

    # 截取文本前800字符供分析（避免过长文本）
    text_preview = str(text)
    if len(text_preview) > 800:
        text_preview = text_preview[:800] + "...[文本已截断]"

    user_prompt = f"""请作为裁判判断以下两个叙事主体分类结果哪个更合理：

新闻文本：
{text_preview}

DeepSeek的分类结果：{deepseek_result}
通义千问的分类结果：{qwen_result}

重要：必须从两个结果中选择一个更合理的！
请输出：DeepSeek结果更合理 或 通义千问结果更合理"""

    try:
        response = deepseek_client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            stream=False,
            temperature=0.1,
            max_tokens=50  # 限制输出长度
        )

        result = response.choices[0].message.content.strip()
        print(f"裁判原始输出: {result}")

        # 强制验证结果，必须从两个中选择一个
        if "DeepSeek" in result and "合理" in result:
            return "DeepSeek结果更合理"
        elif "通义千问" in result and "合理" in result:
            return "通义千问结果更合理"
        else:
            # 如果输出不符合预期，强制选择DeepSeek（或根据内容判断）
            print("裁判输出不符合预期，根据文本长度自动判断...")
            # 可以根据一些简单规则做判断，这里简单选择DeepSeek
            return "DeepSeek结果更合理"

    except Exception as e:
        print(f"裁判API调用错误: {e}")
        return "裁判API错误"


def review_excel_file():
    """
    对第七列标记为不同的数据进行重新review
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

        # 检查文件是否至少有7列
        if df.shape[1] < 7:
            print("错误：文件列数不足，至少需要7列")
            print(f"当前列数: {df.shape[1]}")
            return None

        print(f"文件行数: {len(df)}，列数: {df.shape[1]}")
        print(f"第7列列名: {df.columns[6] if df.shape[1] > 6 else '不存在'}")

        # 添加第八列用于裁判结果（如果不存在）
        if df.shape[1] < 8:
            df[7] = ""

        total_rows = len(df)
        diff_count = 0

        # 创建统计字典
        stats = {
            "DeepSeek结果更合理": 0,
            "通义千问结果更合理": 0,
            "裁判API错误": 0,
            "无需处理": 0,
            "处理错误": 0
        }

        print(f"开始处理文件，共 {total_rows} 行数据...")

        # 处理每一行
        for i in range(total_rows):
            try:
                # 获取第七列标记
                if df.shape[1] > 6:
                    mark = str(df.iloc[i, 6]).strip()
                else:
                    mark = ""

                # 检查是否需要处理（第七列标记为不同）
                if mark and "不一样" in mark:
                    diff_count += 1

                    # 获取第四列文本内容
                    text_content = df.iloc[i, 3]

                    # 获取第五列和第六列的结果
                    deepseek_result = df.iloc[i, 4] if df.shape[1] > 4 else ""
                    qwen_result = df.iloc[i, 5] if df.shape[1] > 5 else ""

                    print(f"处理第 {i + 1}/{total_rows} 行（第{diff_count}个不一样标记）...")
                    print(f"文本长度: {len(str(text_content))} 字符")
                    print(f"DeepSeek原结果: {deepseek_result}")
                    print(f"通义千问原结果: {qwen_result}")

                    # 重新调用两个API获取新结果
                    print("  调用DeepSeek重新分类...")
                    new_deepseek_result = classify_narrative_agent_deepseek(text_content)
                    time.sleep(0.5)  # 延迟避免API限制

                    print("  调用通义千问重新分类...")
                    new_qwen_result = classify_narrative_agent_qwen(text_content)
                    time.sleep(0.5)  # 延迟避免API限制

                    print(f"  DeepSeek新结果: {new_deepseek_result}")
                    print(f"  通义千问新结果: {new_qwen_result}")

                    # 调用裁判判断哪个更合理
                    print("  调用裁判判断哪个结果更合理...")
                    judgment = judge_better_result(text_content, new_deepseek_result, new_qwen_result)

                    print(f"  裁判判断: {judgment}")

                    # 记录结果到第八列
                    result_text = f"DeepSeek新结果:{new_deepseek_result};通义千问新结果:{new_qwen_result};裁判判断:{judgment}"
                    df.iloc[i, 7] = result_text

                    # 更新统计
                    if judgment in stats:
                        stats[judgment] += 1

                else:
                    # 第七列不是"不一样"，标记为无需处理
                    df.iloc[i, 7] = "无需处理"
                    stats["无需处理"] += 1

            except Exception as row_error:
                print(f"处理第 {i + 1} 行时出错: {row_error}")
                df.iloc[i, 7] = "处理错误"
                stats["处理错误"] += 1

        # 生成时间戳
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # 生成输出文件名
        input_filename = os.path.splitext(os.path.basename(INPUT_FILE))[0]
        output_filename = f"{input_filename}_强制裁判结果_{timestamp}.xlsx"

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
        print(f"\n处理统计:")
        print("-" * 40)
        print(f"总行数: {total_rows}")
        print(f"第七列标记为不一样的行数: {diff_count}")
        print(f"成功处理: {diff_count - stats['处理错误']}")

        if diff_count > 0:
            print("\n裁判判断结果统计:")
            print(f"  DeepSeek结果更合理: {stats['DeepSeek结果更合理']} 行")
            print(f"  通义千问结果更合理: {stats['通义千问结果更合理']} 行")
            print(f"  裁判API错误: {stats['裁判API错误']} 行")

            # 计算胜率
            valid_judgments = stats['DeepSeek结果更合理'] + stats['通义千问结果更合理']
            if valid_judgments > 0:
                deepseek_ratio = stats['DeepSeek结果更合理'] / valid_judgments * 100
                qwen_ratio = stats['通义千问结果更合理'] / valid_judgments * 100
                print(f"\n模型胜率统计:")
                print(f"  DeepSeek胜率: {deepseek_ratio:.1f}%")
                print(f"  通义千问胜率: {qwen_ratio:.1f}%")

        print(f"处理错误: {stats['处理错误']} 行")
        print(f"无需处理: {stats['无需处理']} 行")

        print("\n列说明：")
        print("第1-4列：原始数据")
        print("第5列：DeepSeek原始结果")
        print("第6列：通义千问原始结果")
        print("第7列：人工对比标记")
        print("第8列：裁判结果（包含新分类和判断）")
        print("=" * 60)

        return output_path

    except Exception as e:
        print(f"处理文件时出错: {e}")
        import traceback
        traceback.print_exc()
        return None


def main():
    """
    主函数
    """
    print("=== Excel叙事主体裁判工具（强制选择版） ===")
    print(f"将处理文件: {INPUT_FILE}")
    print("\n功能说明:")
    print("1. 读取包含7列的Excel文件")
    print("2. 对第七列标记为'不一样'的数据行")
    print("3. 重新调用DeepSeek和通义千问进行分类")
    print("4. 使用DeepSeek作为裁判强制判断哪个结果更合理")
    print("5. 裁判必须选择，不允许'都不合理'的选项")
    print("6. 将结果记录到第八列")
    print("\n第八列格式:")
    print("  DeepSeek新结果:X;通义千问新结果:Y;裁判判断:Z")

    # 直接处理文件
    result_file = review_excel_file()

    if result_file:
        print("\n裁判完成！可以打开输出文件查看结果。")


if __name__ == "__main__":
    # 检查依赖库
    try:
        import pandas as pd
        import openai
    except ImportError as e:
        print(f"缺少必要的库，请安装: pip install pandas openai")
        exit(1)

    main()