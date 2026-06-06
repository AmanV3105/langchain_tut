from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

embedding = OpenAIEmbeddings(model="text-embedding-3-small", dimensions=32, base_url="https://openrouter.ai/api/v1")

result = embedding.embed_query("Delhi is the capital of India")

print(result)