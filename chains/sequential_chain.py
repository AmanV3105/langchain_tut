from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

llm = HuggingFaceEndpoint(repo_id="Qwen/Qwen3-Coder-Next")
model = ChatHuggingFace(llm = llm)

prompt1 = PromptTemplate(
    template="Write a detailed report on {topic}",
    input_variables='topic'
)

prompt2 = PromptTemplate(
    template="Generate a 5 point summary on the following {text}",
    input_variables='text'
)

parser = StrOutputParser()

chain = prompt1 | model | parser | prompt2 | model | parser
result = chain.invoke({'topic' : 'Football'})

print(result)
chain.get_graph().print_ascii()