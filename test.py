import os  
os.environ["VLLM_BASE_URL"] = "http://localhost:11421/v1"

os.environ["VLLM_API_KEY"] = "EMPTY"
    
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

client = ChatOpenAI(
    api_key="EMPTY",
    base_url="http://localhost:11421/v1",
    model="./Qwen3-8B",
    temperature=0.0,
)

# 模拟 OpenIE 的 NER prompt
messages = [
    SystemMessage("Your task is to extract named entities from the given paragraph.\nRespond with a JSON list of entities.\nStrictly follow the required JSON format."),

    HumanMessage('Paragraph:\n```\nRadio City is India\'s first private FM radio station and was started on 3 July 2001.\n```\n'),
    AIMessage('{"named_entities": ["Radio City", "India", "3 July 2001"]}'),
    HumanMessage('Paragraph:\n```\nApple Inc. is headquartered in Cupertino. Tim Cook is the CEO.\n```\n'),
]

response = client.invoke(messages)
print("===== 模型原始输出 =====")
print(repr(response.content))
print("========================")
