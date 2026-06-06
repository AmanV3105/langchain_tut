from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
import streamlit as st
from langchain_core.prompts import PromptTemplate, load_prompt

load_dotenv()

llm = HuggingFaceEndpoint(repo_id="Qwen/Qwen3-Coder-Next")
model = ChatHuggingFace(llm = llm)

st.header("Research Tool")
# user_input = st.text_input("Enter Your Prompt")

paper_input = st.selectbox( "Select Research Paper Name", ["Attention Is All You Need", "BERT: Pre-training of Deep Bidirectional Transformers", "GPT-3: Language Models are Few-Shot Learners", "Diffusion Models Beat GANs on Image Synthesis"] )
style_input = st.selectbox( "Select Explanation Style", ["Beginner-Friendly", "Technical", "Code-Oriented", "Mathematical"] ) 
length_input = st.selectbox( "Select Explanation Length", ["Short (1-2 paragraphs)", "Medium (3-5 paragraphs)", "Long (detailed explanation)"] )

template = load_prompt('template.json')

if(st.button('Summarize')):
    # result = model.invoke(user_input)
    # st.write(result.content)
    # prompt = template.invoke({
    #     'paper_input' : paper_input,
    #     'length_input' : length_input,
    #     'style_input': style_input
    # })

    # result = model.invoke(prompt)
    chain = template | model
    result = chain.invoke({
        'paper_input' : paper_input,
        'length_input' : length_input,
        'style_input': style_input
    })
    st.write(result.content)

