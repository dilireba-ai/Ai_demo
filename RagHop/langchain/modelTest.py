# coding : utf-8

"""
@Time   : 2026/3/16-12:02
@Author : smile
"""
# from dotenv import load_dotenv

# load_dotenv()
import os

from config import Config
from langchain_openai import ChatOpenAI

# llm = ChatOpenAI()
qwllm = ChatOpenAI(api_key=Config.api_key,
                   base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
                   model="qwen-plus")
dpllm = ChatOpenAI(api_key=os.getenv("DEEPSEEK_API_KE٧"),
                   base_url="https://api.deepseek.com",
                   model="deepseek-chat")

# 直接提供问题,并调用LLm
response = qwllm.invoke("什么是大模型?")
print(response)
print("=" * 50)
print(response.content)
