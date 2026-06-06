from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv

load_dotenv()

embedding = HuggingFaceEmbeddings(model_name="jinaai/jina-embeddings-v5-text-small")

result = embedding.embed_query("Delhi is the capital of india")
print(result)