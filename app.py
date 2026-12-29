
import streamlit as st
from dotenv import load_dotenv
from rag import ask_question, load_vectorstore, create_vectorstore

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="RAG-Based Question Answering System",
    page_icon="📚",
    layout="wide",
)

# Main heading
st.title("📚 RAG-Based Question Answering System")
st.caption(
    "An AI-powered document question answering system "
    "using Retrieval-Augmented Generation (RAG)."
)

# Sidebar settings
with st.sidebar:
    st.header("⚙️ System Configuration")

    st.markdown(
        """
        **Technology Stack**

        - **LLM:** Groq (GPT-OSS 120B)
        - **Embeddings:** HuggingFace
        - **Vector Database:** ChromaDB
        - **Framework:** LangChain
        - **Interface:** Streamlit
        """
    )

    st.divider()

    if st.button("🔄 Rebuild Knowledge Base", use_container_width=True):
        try:
            with st.spinner(
                "Processing documents and rebuilding knowledge base..."
            ):
                create_vectorstore()
                st.session_state.vectorstore = load_vectorstore()

            st.success("Knowledge base rebuilt successfully!")

        except Exception as exc:
            st.error(f"Error rebuilding knowledge base: {exc}")

    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Load vector database
if "vectorstore" not in st.session_state:
    try:
        with st.spinner("Loading document knowledge base..."):
            st.session_state.vectorstore = load_vectorstore()

    except FileNotFoundError:
        st.warning(
            "Knowledge base not found. Please add PDF files to the "
            "documents folder and click 'Rebuild Knowledge Base'."
        )
        st.stop()

    except Exception as exc:
        st.error(f"Could not load knowledge base: {exc}")
        st.stop()

# Display previous conversation
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User question input
question = st.chat_input(
    "Ask a question about your uploaded PDF documents..."
)

if question:

    # Display user question
    st.session_state.messages.append(
        {"role": "user", "content": question}
    )

    with st.chat_message("user"):
        st.markdown(question)

    # Generate AI response
    with st.chat_message("assistant"):
        with st.spinner(
            "Searching documents and generating an answer..."
        ):
            try:
                answer = ask_question(
                    question,
                    st.session_state.vectorstore,
                )

                st.markdown(answer)

            except Exception as exc:
                answer = f"Error: {exc}"
                st.error(answer)

    # Save assistant response
    st.session_state.messages.append(
        {"role": "assistant", "content": answer}
    )
