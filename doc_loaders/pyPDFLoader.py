from langchain_community.document_loaders import PyPDFLoader
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate

loader = PyPDFLoader('dl-curriculum.pdf')

docs = loader.load()

print(len(docs))