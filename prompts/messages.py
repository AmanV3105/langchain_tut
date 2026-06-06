from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv

load_dotenv()
messages = [
    SystemMessage(content="You are a helpfull assisstant"),
    HumanMessage(content="Tell me about Langchain")
]

llm = HuggingFaceEndpoint(repo_id="Qwen/Qwen3-Coder-Next")
model = ChatHuggingFace(llm = llm)

result = model.invoke(messages)
messages.append(AIMessage(content=result.content))

print(messages)