from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser, PydanticOutputParser
from langchain_core.runnables import RunnableParallel , RunnableBranch, RunnableLambda
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from typing import Literal

load_dotenv()

llm = HuggingFaceEndpoint(repo_id="Qwen/Qwen3-Coder-Next")
model = ChatHuggingFace(llm = llm)

class Feedback(BaseModel):
    sentiment : Literal['negative', 'positive'] = Field(description="Classify the text as positive or negative")

parser1 = StrOutputParser()
parser2 = PydanticOutputParser(pydantic_object=Feedback)

prompt1 = PromptTemplate(
    template="Give the sentiment on the following feedback : {feedback} \n {format_instruction}",
    input_variables='feedback',
    partial_variables={'format_instruction' : parser2.get_format_instructions()}
)

prompt2 = PromptTemplate(
    template="Write an appropriate response to this positive feedback \n {feedback}",
    input_variables='feedback'
)
prompt3 = PromptTemplate(
    template="Write an appropriate response to this negative feedback \n {feedback}",
    input_variables='feedback'
)

chain1 = prompt1 | model | parser2

chain2 = RunnableBranch(
    (lambda x : x.sentiment == 'positive', prompt2 | model | parser1),
    (lambda x : x.sentiment == 'negative', prompt3 | model | parser1),
    RunnableLambda(lambda x : "Could not find sentiment")
)

final_chain = chain1 | chain2

result = final_chain.invoke({'feedback' : 'This phone has good battery.'})
print(result)
final_chain.get_graph().print_ascii()

# chain2.get_graph().print_ascii()