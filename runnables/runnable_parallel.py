from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
from langchain_core.runnables import RunnableSequence, RunnableParallel
from _hf_setup import create_chat_model

load_dotenv()

model = create_chat_model(repo_id="Qwen/Qwen3-Coder-Next")


prompt1 = PromptTemplate(template="Generate a tweet on this {topic}", input_variables=["topic"])
prompt2 = PromptTemplate(template="Generate a linkedin tweet on this {topic}", input_variables=["topic"])

parser = StrOutputParser()

chain = RunnableParallel({
    'tweet' : RunnableSequence(prompt1, model, parser),
    'linkedin' : RunnableSequence(prompt2, model, parser) 
})

result_dict = chain.invoke({"topic" : "RCB"})
print("tweet :", result_dict["tweet"])
print("-------------------------------")
print("Linkedin :", result_dict["linkedin"])
