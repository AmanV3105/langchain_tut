
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()

models = ChatOpenAI(base_url="https://openrouter.ai/api/v1", model="gpt-5.2", max_completion_tokens=16, temperature=1.8)

result = models.invoke("what is the capital of india?")

print(result.content)

