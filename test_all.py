# 加载环境变量
from dotenv import load_dotenv
import os
load_dotenv()

# ---------------------- 1. 通义千问对话（必成功） ----------------------
from openai import OpenAI

client = OpenAI(
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
)

print("=== 通义千问对话 ===")
response = client.chat.completions.create(
    model="qwen-turbo",
    messages=[{"role": "user", "content": "你好，介绍一下自己"}]
)
print("回答：", response.choices[0].message.content)

# ---------------------- 2. 阿里云官方文生图（必成功） ----------------------
from dashscope import ImageSynthesis
ImageSynthesis.api_key = os.getenv("DASHSCOPE_API_KEY")

print("\n=== 正在生成图片 ===")
rsp = ImageSynthesis.call(
    model="wanx2.1-t2i-turbo",
    prompt="一只可爱的小猫在花园里",
    n=1,
    size="1024*1024"
)

if rsp.status_code == 200:
    print("✅ 图片生成成功！")
    for result in rsp.output.results:
        print("图片地址：", result.url)
else:
    print("❌ 错误：", rsp.message)