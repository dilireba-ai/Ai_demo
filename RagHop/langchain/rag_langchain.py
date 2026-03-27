# coding : utf-8

"""
@Time   : 2026/3/16-12:54
@Author : smile
@TODO   : 
"""
import vector
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
prompt=ChatPromptTemplate.from_template (""" 仅根据提供的上下文回答以下问题:
<context>
{context}
</context>
问题:{input}""")


from langchain_openai import ChatOpenAI
llm = ChatOpenAI(api_key=os.getenv("DEEPSEEK_API_KEY"""),
base_url="https://api.deepseek.com",
model="deepseek-chat")

#创建文档组合链将文档内容和用户问题组合成一个完整的提示,然后传递给语言模型生成回各
document_chain = create_stuff_documents_chain(llm, prompt)
from langchain.chains.retrieval import create_retrieval_chain
retriever = vector.as_retriever()
retriever.search_kwargs={"k":3} #限制为最多检索3个文档
#创建检索链 该链结合了检索器和文档组合链,实现了从向量数据库中检索相关文档,并将这些文档与用户问题组合成提示
retrieval_chain = create_retrieval_chain(retriever, document_chain)
#调用检索链并获取回答
response=retrieval_chain.invoke({"input":"森林草原火灾的扑救?"})
print(response["answer"])



import os
import vector
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# 提示词模板
prompt = ChatPromptTemplate.from_template("""
仅根据提供的上下文回答以下问题:
<context>
{context}
</context>
问题:{input}
""")

# 配置大模型
from langchain_openai import ChatOpenAI
llm = ChatOpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com",
    model="deepseek-chat"
)
init_chat_model(
    model="deepseek_chat",
)

# 配置检索器
retriever = vector.as_retriever(search_kwargs={"k": 3})

# 格式化文档函数
def format_docs(docs):
    return "\n".join(doc.page_content for doc in docs)

# 🔥 LCEL 原生构建 RAG 链（替代旧的create_retrieval_chain）
rag_chain = (
    {
        "context": retriever | format_docs,
        "input": RunnablePassthrough()
    }
    | prompt
    | llm
    | StrOutputParser()
)

# 调用并输出
answer = rag_chain.invoke("森林草原火灾的扑救?")
print(answer)
