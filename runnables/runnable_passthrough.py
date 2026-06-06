from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
from langchain_core.runnables import RunnableSequence, RunnableParallel, RunnablePassthrough
from _hf_setup import create_chat_model

load_dotenv()

prompt1 = PromptTemplate(template="Generate a joke on this {topic}", input_variables={"topic"})
prompt2 = PromptTemplate(template = "Explain the following joke - {text}", input_variables={"text"})
model = create_chat_model(repo_id="Qwen/Qwen3-Coder-Next")

parser = StrOutputParser()

joke_gen_chain = RunnableSequence(prompt1, model, parser)
parallel_chain = RunnableParallel({
    'joke' : RunnablePassthrough(),
    'explanation' : RunnableSequence(prompt2, model, parser)
})

result_chain = RunnableSequence(joke_gen_chain, parallel_chain)

print(result_chain.invoke({'topic' : "football"}))
