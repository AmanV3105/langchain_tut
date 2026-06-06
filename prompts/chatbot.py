from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from dotenv import load_dotenv

load_dotenv()

llm = HuggingFaceEndpoint(repo_id="Qwen/Qwen3-Coder-Next")
model = ChatHuggingFace(llm = llm)

chat_history = [
    SystemMessage(content="You are a helpful AI Assisstant")
]

while True:
    user_input = input('You : ')
    chat_history.append(HumanMessage(content=user_input))
    if user_input == 'Exit' :
        break

    result = model.invoke(user_input)
    chat_history.append(AIMessage(content=result.content))
    print(result.content)

print(chat_history)
