import streamlit as st
from CODING_ASSISTANT import ask_assistant

st.title("CoderX - A Programming Assistant")
st.write("Ask questions about python programming...")

if "messages" not in st.session_state:
    st.session_state.messages = []
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

prompt = st.chat_input("Ask a Python question (type 'exit' to quit)")
if prompt:
    if prompt.lower() == "exit":
        st.write("Goodbye, see you later!")
        st.stop()
    if prompt.lower() == "hello":
        st.write("Hello, how can I help you today?")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = ask_assistant(prompt)
        st.markdown(response)

    st.session_state.messages.append(
        {"role": "assistant", "content": response})
    