from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
from langchain_core.runnables import RunnableSequence, RunnableBranch, RunnablePassthrough
from _hf_setup import create_chat_model

load_dotenv()
model = create_chat_model(repo_id="Qwen/Qwen3-Coder-Next")

prompt1 = PromptTemplate(template= "Generate a report on the {topic}", input_variables=["topic"])
prompt2 = PromptTemplate(template="Summarize the following {text}", input_variables=["text"])

parser = StrOutputParser()
report_gen_chain = RunnableSequence(prompt1 , model , parser)

result_chain = RunnableBranch(
    (lambda x : len(x.split()) > 200 , RunnableSequence(prompt2, model, parser)),
    RunnablePassthrough()
)

final_chain = RunnableSequence(report_gen_chain, result_chain)
print(final_chain.invoke({"topic" : "Russia vs Ukraine"}))
