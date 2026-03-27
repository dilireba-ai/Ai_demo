# coding : utf-8

"""
@Time   : 2026/3/16-12:45
@Author : smile
@TODO   : 
"""

from dotenv import load_dotenv
# 导入和使用WebBaseLoader
from langchain_community.document_loaders import WebBaseLoader

load_dotenv()
import bs4
import os

loader = WebBaseLoader(
    web_path="https://www.gov.cn/zhengce/content/202511/content_7049204.htm",
    bs_kwargs=dict(parse_only=bs4.SoupStrainer(id="UCAAP-CONTENT"))
)
docs = loader.load()
# print(docs)
# exit()
# 对于嵌入模型,这里通过API调用
from langchain_openai import OpenAIEmbeddings
from langchain_community.embeddings import DashScopeEmbeddings

# OpenAI
embeddings = OpenAIEmbeddings()
# Qwen
llm_embeddings = DashScopeEmbeddings(
    model="text-embedding-v3", dashscope_api_key=os.goetenv("DASHSCOPE_API_KEY"))

#使用此嵌入模型将文档摄取到矢量存储中
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
#使用分割器分割文档
text_splitter = RecursiveCharacterTextSplitter(chunkk_size=500, chunk_overlap=50)
documents = text_splitter.split_documents(docs)
print(len(documents))
#向量存储 embeddings 会将 documents中的每个文本片段转换为向量,并将这些向量存储在FAISS向量数据库中
vector = FAISS.from_documents(documents, llm_embeddings)
