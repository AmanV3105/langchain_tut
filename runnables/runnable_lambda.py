from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
from langchain_core.runnables import RunnableSequence, RunnableParallel, RunnablePassthrough, RunnableLambda
from _hf_setup import create_chat_model

load_dotenv()

prompt = PromptTemplate(template="Generate a joke on this (only generate joke no any extra word) {topic}", input_variables=["topic"])
model = create_chat_model(repo_id="Qwen/Qwen3-Coder-Next")

parser = StrOutputParser()

joke_gen_chain = RunnableSequence(prompt, model, parser)
parallel_chain = RunnableParallel({
    'joke' : RunnablePassthrough(),
    'word_count' : RunnableLambda(lambda x : len(x.split()))
})
result_chain = RunnableSequence(joke_gen_chain, parallel_chain)

print(result_chain.invoke({"topic" : "AI"}))
