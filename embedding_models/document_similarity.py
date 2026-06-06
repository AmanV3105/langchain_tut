from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv()

documents = [
    "Virat Kohli is an Indian cricketer known for his aggressive batting and leadership.",
    "MS Dhoni is a former Indian captain famous for his calm demeanor and finishing skills.",
    "Sachin Tendulkar, also known as the 'God of Cricket', holds many batting records.",
    "Rohit Sharma is known for his elegant batting and record-breaking double centuries.",
    "Jasprit Bumrah is an Indian fast bowler known for his unorthodox action and yorkers."
]

query = 'tell me about Virat Kohli'

embeddings = OpenAIEmbeddings(model="text-embedding-3-large", dimensions=100, base_url="https://openrouter.ai/api/v1")

embeddng_docs = embeddings.embed_documents(documents)
embedding_query = embeddings.embed_query(query)

similarity = cosine_similarity([embedding_query], embeddng_docs)[0]

index, scores = sorted(list(enumerate(similarity)), key = lambda x : x[1])[-1]

print(query)
print("Similarity Score : ", scores)
print("Most Similar Document : ", documents[index])