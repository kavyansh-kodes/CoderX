import requests
import joblib
import numpy as np
from openai import OpenAI
from sklearn.metrics.pairwise import cosine_similarity
import streamlit as st

groq_key = st.secrets["GROQ_API_KEY"]
jina_key = st.secrets["JINA_KEY"]
df = joblib.load("doc_embeddings.pkl")
emb_matrix = np.vstack([np.array(e).flatten() for e in df["embedding"]])
client = OpenAI(api_key=groq_key, base_url="https://api.groq.com/openai/v1")

def create_embeddings(text_list):
    url = "https://api.jina.ai/v1/embeddings"
    headers = {
        "Authorization": f"Bearer {jina_key}",
        "Content-Type": "application/json" }
    data = {
        "model": "jina-embeddings-v2-base-en",
        "input": text_list }
    response = requests.post(url, headers=headers, json=data)
    result = response.json()
    if "data" not in result:
        raise Exception(f"Jina API Error: {result}")
    embeddings = [np.array(item["embedding"], dtype=np.float32) for item in result["data"]]
    return embeddings


def detect_querry_type(text):
    code_indicators = ["def","for","while","print(","import","=","elif",":"]
    error_indicators = ["error","bug","traceback","exception"]
    code = any(x in text for x in code_indicators)
    error = any(x in text for x in error_indicators)
    if code and error:
        return "debug"
    elif code:
        return "explain"
    else:
        return "docs"

def Prompts(chunks,question):
    context = "\n\n".join(chunks)
    mode = detect_querry_type(question)
    if mode == "debug" :
        prompt = f"""
        You are an excellent python debugging assistant
        Analyze the given code and explain the issue
        Tasks:
        1. Explain what the code is doing.
        2.Identify bugs, errors and issues.
        3.Suggest fixing methods.
        4.Provide corrected code.
         QUESTION : ''' python {question} """
    elif mode == "explain":
        prompt = f"""
        You are an excellent python code tutor
        Explain the following code clearly.
        Tasks:
        1. Describe what the code is doing.
        2. Mention important concepts.
        3.Explain each step.
        QUESTION : ''' python {question}  """
    else:
        prompt = f"""
        You are an excellent python assistant
        Use the information from the documentation and answer the question.
        DOCS: {context}
        QUESTION: {question} 
        Give proper explanations and examples if possible """
    return prompt

def ask_assistant(question):
    top_results = 3
    ques_embeddings = np.array(create_embeddings([question])[0]).flatten()
    print(type(ques_embeddings))
    similarities = cosine_similarity(emb_matrix,[ques_embeddings]).flatten()
    max_index = similarities.argsort()[::-1][0:top_results]
    newdf = df.loc[max_index]["text"].tolist()
    Prompt = Prompts(newdf,question)
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[  {"role": "user", "content": Prompt} ],temperature=0.7 )
    answer = response.choices[0].message.content
    return answer

if __name__ == "__main__":
    while True:
        ques = input("\n Ask a python question (type exit to quit): ")
        if ques.strip() == "":
            continue
        if ques.lower() == "exit":
            print("Goodbye, see you later!")
            break
        ans = ask_assistant(ques)
        print("\n Here is the answer:")
        print(ans)