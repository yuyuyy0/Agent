from langchain import OpenAI, PromptTemplate, LLMChain
from dotenv import load_dotenv
import os
import json

# -------------------------- 1. 初始化配置 --------------------------
# 加载环境变量（需在 .env 文件中配置 OPENAI_API_KEY）
load_dotenv()
openai_api_key = os.getenv("OPENAI_API_KEY")

# 初始化大语言模型（可替换为国内模型如文心一言、通义千问）
llm = OpenAI(
    temperature=0.7,  # 控制生成创意度
    openai_api_key=openai_api_key,
    max_tokens=500
)

# -------------------------- 2. 定义各 Agent 模块 --------------------------

# Agent 1: 商品信息提取专家
product_info_template = """
你是商品信息提取专家，请从用户输入中提取以下关键信息并以JSON格式返回：
- 商品名称、品牌、型号
- 核心特点（3-5个）
- 适用场景
- 目标用户

用户输入：{user_input}
仅返回JSON，不要其他文本。
"""
product_info_chain = LLMChain(
    llm=llm,
    prompt=PromptTemplate(input_variables=["user_input"], template=product_info_template)
)

# Agent 2: 商品描述生成专家
product_desc_template = """
你是电商文案专家，请根据商品信息生成200字左右的商品详情页描述，要求：
- 突出核心卖点
- 激发购买欲望
- 语言口语化但专业

商品信息：{product_info}
商品描述：
"""
product_desc_chain = LLMChain(
    llm=llm,
    prompt=PromptTemplate(input_variables=["product_info"], template=product_desc_template)
)

# Agent 3: 营销文案生成专家
marketing_copy_template = """
你是社交媒体营销专家，请根据商品信息生成一条小红书/微博文案：
- 字数100字内
- 带2-3个话题标签
- 轻松有网感

商品信息：{product_info}
营销文案：
"""
marketing_copy_chain = LLMChain(
    llm=llm,
    prompt=PromptTemplate(input_variables=["product_info"], template=marketing_copy_template)
)

# Agent 4: 评论分析专家
review_analysis_template = """
你是评论分析专家，请分析以下历史评论并按格式输出：
- 3个主要优点
- 2个改进建议

历史评论：{reviews}
输出格式：
优点：
1. xxx
2. xxx
3. xxx
改进建议：
1. xxx
2. xxx
"""
review_analysis_chain = LLMChain(
    llm=llm,
    prompt=PromptTemplate(input_variables=["reviews"], template=review_analysis_template)
)

# Agent 5: 客服回复专家
customer_service_template = """
你是专业电商客服，请根据商品信息友好回复用户问题：
- 态度亲切
- 回答准确
- 引导购买

商品信息：{product_info}
用户问题：{question}
客服回复：
"""
customer_service_chain = LLMChain(
    llm=llm,
    prompt=PromptTemplate(input_variables=["product_info", "question"], template=customer_service_template)
)

# -------------------------- 3. 组装全链路系统 --------------------------
def e_commerce_content_pipeline(user_input, sample_reviews, common_question):
    print("="*50)
    print("       电商内容全链路生成多 Agent 系统")
    print("="*50)

    # 步骤1: 提取商品信息
    print("\n[步骤1] 提取商品信息...")
    product_info = product_info_chain.run(user_input).strip()
    print(f"✅ 完成：\n{product_info}")

    # 步骤2: 生成商品描述
    print("\n[步骤2] 生成商品描述...")
    product_desc = product_desc_chain.run(product_info).strip()
    print(f"✅ 完成：\n{product_desc}")

    # 步骤3: 生成营销文案
    print("\n[步骤3] 生成营销文案...")
    marketing_copy = marketing_copy_chain.run(product_info).strip()
    print(f"✅ 完成：\n{marketing_copy}")

    # 步骤4: 分析历史评论
    print("\n[步骤4] 分析用户评论...")
    review_analysis = review_analysis_chain.run(sample_reviews).strip()
    print(f"✅ 完成：\n{review_analysis}")

    # 步骤5: 生成客服回复
    print("\n[步骤5] 生成客服回复...")
    cs_response = customer_service_chain.run(
        product_info=product_info, question=common_question
    ).strip()
    print(f"✅ 完成：\n{cs_response}")

    # 汇总结果
    return {
        "product_info": product_info,
        "product_desc": product_desc,
        "marketing_copy": marketing_copy,
        "review_analysis": review_analysis,
        "customer_service": cs_response
    }

# -------------------------- 4. 测试系统 --------------------------
if __name__ == "__main__":
    # 测试输入：商品信息
    test_product_input = """
    我要卖一款无线蓝牙耳机：品牌SoundMax，型号X-Pro，
    核心卖点：主动降噪、30小时续航、Hi-Fi音质、IPX5防水，
    适用场景：运动、办公、通勤，目标用户是18-35岁白领学生。
    """

    # 测试输入：历史评论
    test_reviews = """
    1. 降噪太牛了，地铁里完全安静！
    2. 续航一周不用充，懒人福音。
    3. 音质清澈，听流行歌超赞。
    4. 戴着跑步很稳，出汗不怕。
    5. 耳机盒要是能小点就好了。
    6. 戴久了耳朵有点疼。
    """

    # 测试输入：常见问题
    test_question = "这款耳机跑步戴会掉吗？出汗会不会坏？"

    # 运行系统
    results = e_commerce_content_pipeline(
        test_product_input, test_reviews, test_question
    )

    # 可选：保存结果到文件
    # with open("e_commerce_results.json", "w", encoding="utf-8") as f:
    #     json.dump(results, f, ensure_ascii=False, indent=4)
