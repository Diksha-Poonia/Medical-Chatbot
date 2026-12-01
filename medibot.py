import os
import streamlit as st

from langchain_huggingface import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA

from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq


## Uncomment the following files if you're not using pipenv as your virtual environment manager
#from dotenv import load_dotenv, find_dotenv
#load_dotenv(find_dotenv())


DB_FAISS_PATH = "vectorstore/db_faiss"

# Groq retires models from time to time (llama-4-maverick was shut down on 2026-03-09).
# To switch model without editing code, set GROQ_MODEL in the app's secrets.
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"

CUSTOM_PROMPT_TEMPLATE = """
Use the pieces of information provided in the context to answer user's question.
If you dont know the answer, just say that you dont know, dont try to make up an answer.
Dont provide anything out of the given context

Context: {context}
Question: {question}

Start the answer directly. No small talk please.
"""


def get_setting(name, default=None):
    """Read a setting from environment variables, then from Streamlit secrets."""
    value = os.environ.get(name)
    if value:
        return value
    try:
        return st.secrets.get(name, default)
    except Exception:
        return default


@st.cache_resource
def get_vectorstore():
    embedding_model = HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')
    db = FAISS.load_local(DB_FAISS_PATH, embedding_model, allow_dangerous_deserialization=True)
    return db


def set_custom_prompt(custom_prompt_template):
    prompt = PromptTemplate(template=custom_prompt_template, input_variables=["context", "question"])
    return prompt


def format_sources(source_documents):
    """Turn the retrieved chunks into a short list of encyclopedia pages."""
    pages = []
    for doc in source_documents:
        page = doc.metadata.get("page")
        if isinstance(page, int) and page + 1 not in pages:
            pages.append(page + 1)  # stored page numbers start at 0
    if not pages:
        return ""
    return "\n\n**Source:** Gale Encyclopedia of Medicine, page " + ", ".join(str(p) for p in pages)


def main():
    st.title("Ask Chatbot!")
    st.caption("Answers come from the Gale Encyclopedia of Medicine. "
               "This is a student project, not medical advice. Please see a doctor for health concerns.")

    if 'messages' not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        st.chat_message(message['role']).markdown(message['content'])

    prompt = st.chat_input("Pass your prompt here")

    if prompt:
        st.chat_message('user').markdown(prompt)
        st.session_state.messages.append({'role': 'user', 'content': prompt})

        groq_api_key = get_setting("GROQ_API_KEY")
        if not groq_api_key:
            st.error("GROQ_API_KEY is missing. Add it in the app's Secrets settings "
                     "(or in a .env file when running on your own computer).")
            return

        try:
            with st.spinner("Thinking..."):
                vectorstore = get_vectorstore()

                qa_chain = RetrievalQA.from_chain_type(
                    llm=ChatGroq(
                        model_name=get_setting("GROQ_MODEL", DEFAULT_GROQ_MODEL),
                        temperature=0.0,
                        groq_api_key=groq_api_key,
                    ),
                    chain_type="stuff",
                    retriever=vectorstore.as_retriever(search_kwargs={'k': 3}),
                    return_source_documents=True,
                    chain_type_kwargs={'prompt': set_custom_prompt(CUSTOM_PROMPT_TEMPLATE)}
                )

                response = qa_chain.invoke({'query': prompt})

            result = response["result"]
            result_to_show = result + format_sources(response["source_documents"])
            st.chat_message('assistant').markdown(result_to_show)
            st.session_state.messages.append({'role': 'assistant', 'content': result_to_show})

        except Exception as e:
            st.error(f"Error: {str(e)}")


if __name__ == "__main__":
    main()
