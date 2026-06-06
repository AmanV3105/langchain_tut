from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
from langchain_core.runnables import RunnableSequence
from _hf_setup import create_chat_model

load_dotenv()

prompt = PromptTemplate(template="Generate a joke on this {topic}", input_variables={"topic"})
model = create_chat_model(repo_id="Qwen/Qwen3-Coder-Next")

parser = StrOutputParser()

chain = RunnableSequence(prompt, model, parser)
print(chain.invoke({"topic" : "Virat Kohli"}))
