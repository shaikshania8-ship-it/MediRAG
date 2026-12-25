import streamlit as st
import os
from pathlib import Path
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


# -----------------------------
# PATH CONFIGURATION
# -----------------------------

PROJECT_DIR = Path(__file__).resolve().parent

INDEX_PATH = PROJECT_DIR / "faiss_index"

# Load local environment variables if available
load_dotenv(PROJECT_DIR / ".env", override=True)


# -----------------------------
# PAGE CONFIGURATION
# -----------------------------

st.set_page_config(
    page_title="MediRAG",
    page_icon="🩺",
    layout="centered"
)


# -----------------------------
# INITIALIZE RAG
# -----------------------------

@st.cache_resource
def initialize_rag():

    # Get API key from Streamlit Secrets or local environment
    api_key = st.secrets.get("GROQ_API_KEY") or os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError(
            "Groq API key not found. Configure GROQ_API_KEY in Streamlit Secrets."
        )

    # Check whether FAISS index exists
    if not (INDEX_PATH / "index.faiss").exists():
        raise FileNotFoundError(
            f"Saved FAISS index not found at: {INDEX_PATH}"
        )

    if not (INDEX_PATH / "index.pkl").exists():
        raise FileNotFoundError(
            f"FAISS metadata file not found at: {INDEX_PATH}"
        )

    # Load embedding model
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # Load saved FAISS vector database
    vectorstore = FAISS.load_local(
        str(INDEX_PATH),
        embeddings,
        allow_dangerous_deserialization=True
    )

    retriever = vectorstore.as_retriever(
        search_kwargs={"k": 4}
    )

    # Initialize Groq LLM
    llm = ChatGroq(
        model="openai/gpt-oss-120b",
        temperature=0,
        api_key=api_key
    )

    # RAG prompt
    prompt = ChatPromptTemplate.from_template("""
    You are MediRAG, an educational medical information chatbot.

    Answer ONLY using the provided PDF context.

    Rules:
    1. Never invent medical information.
    2. If context is insufficient, say:
       "I could not find sufficient information in my medical guide."
    3. Never diagnose diseases.
    4. Never prescribe medicines or dosages.
    5. Use simple English.
    6. Mention relevant PDF page numbers.
    7. Provide educational information only.

    CONTEXT:
    {context}

    QUESTION:
    {question}

    ANSWER:
    """)

    rag_chain = prompt | llm | StrOutputParser()

    return retriever, rag_chain


# -----------------------------
# USER INTERFACE
# -----------------------------

st.title("🩺 MediRAG")

st.subheader(
    "Intelligent Medical Chatbot Using RAG"
)

st.write(
    "Ask questions about diabetes, nutrition "
    "and related topics covered in the medical guide."
)

st.info(
    "Educational information only. "
    "This chatbot does not provide diagnosis or treatment."
)


# -----------------------------
# LOAD RAG COMPONENTS
# -----------------------------

try:

    with st.spinner("Loading MediRAG..."):

        retriever, rag_chain = initialize_rag()

    st.success("MediRAG is ready!")

except Exception as e:

    st.error(f"Initialization error: {e}")
    st.stop()


# -----------------------------
# CHAT HISTORY
# -----------------------------

if "messages" not in st.session_state:

    st.session_state.messages = []


for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant" and message.get("sources"):

            with st.expander("📚 PDF Sources"):

                for page in message["sources"]:

                    st.write(f"Page {page}")


# -----------------------------
# USER QUESTION
# -----------------------------

question = st.chat_input(
    "Ask your medical question..."
)


if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):

        st.markdown(question)

    with st.chat_message("assistant"):

        with st.spinner("Searching medical guide..."):

            try:

                retrieved_docs = retriever.invoke(question)

                context = "\n\n".join(
                    f"Page {doc.metadata.get('page', 'Unknown')}:\n"
                    f"{doc.page_content}"
                    for doc in retrieved_docs
                )

                answer = rag_chain.invoke({
                    "context": context,
                    "question": question
                })

                pages = sorted(set(
                    doc.metadata.get("page", "Unknown")
                    for doc in retrieved_docs
                ))

                st.markdown(answer)

                with st.expander("📚 PDF Sources"):

                    for page in pages:

                        st.write(f"Page {page}")

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": pages
                })

            except Exception as e:

                st.error(f"Error generating answer: {e}")


# -----------------------------
# FOOTER
# -----------------------------

st.divider()

st.caption(
    "MediRAG | Retrieval-Augmented Generation | "
    "Educational Information Only"
)
