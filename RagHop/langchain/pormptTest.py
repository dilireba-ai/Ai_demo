# coding : utf-8

"""
@Time   : 2026/3/16-12:16
@Author : smile
@TODO   : 
"""
import llm
from langchain_core.output_parsers import JsonOutputParser
# 我们也可以创建prompt template，并引入一些变量到prompt template中，这样在应用的时候更加灵活
from langchain_core.prompts import chatPromptTemplate

# 需要注意的一点是，这里需要指明具体的role，在这里是system和用户
prompt = chatPromptTemplate.from_messages([("system", "您是世界级的技术文档编写者"),
                                           ("user", "{input}")
                                           # {input}为变量
                                           ])
outer_parser = JsonOutputParser()

print(prompt)
result = llm.invoke(prompt.format(input="大模型中的Langchain是什么"))
print(result)
# 我们可以把prompt和具体llm的调用和在一起(通过chain，chain可以理解为sequence of calls totake)Linux ps auxgrep redis
chain =prompt |llm |outer_parser
chain.invoke({"input":"大模型中的Langchain是什么?"})
chain.invoke({"input":"Langchain是什么?问题用question 回答用answer用JSON格式回复"})