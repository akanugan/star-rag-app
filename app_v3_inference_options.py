import torch
import streamlit as st
import os
import shutil
from dotenv import load_dotenv
import pandas as pd
import numpy as np

# Workaround for Streamlit-Torch incompatibility (must be placed before other torch-related imports)
try:
    torch.classes.__path__ = []
except AttributeError:
    pass

# --- Define STARDocumentRAG class first ---
class STARDocumentRAG:
    # Your STARDocumentRAG class definition goes here
    # (Including __init__, create_vector_store, get_conversational_rag_chain,
    # get_response, etc. as per our previous discussions).
    # I'll put a placeholder for brevity, but use your actual class code.
    def __init__(self, vector_db_path="./vector_db", data_path="./star_docs"):
        from langchain_community.document_loaders import PyPDFLoader, TextLoader, Docx2txtLoader, UnstructuredExcelLoader, UnstructuredHTMLLoader
        from langchain.text_splitter import RecursiveCharacterTextSplitter
        from langchain_community.vectorstores import Chroma
        from langchain_community.embeddings import SentenceTransformerEmbeddings
        from langchain.chains import create_history_aware_retriever, create_retrieval_chain
        from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
        from langchain_openai import ChatOpenAI
        from langchain_anthropic import ChatAnthropic
        from langchain_groq import ChatGroq
        from langchain_mistralai import ChatMistralAI
        from langchain_core.messages import HumanMessage, AIMessage

        self.vector_db_path = vector_db_path
        self.data_path = data_path
        self.vector_store = None
        self.embeddings = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")
        self.llm_model = None

        # Load environment variables
        load_dotenv()
        self.openai_api_key = os.getenv("OPENAI_API_KEY")
        self.anthropic_api_key = os.getenv("ANTHROPIC_API_KEY")
        self.groq_api_key = os.getenv("GROQ_API_KEY")
        self.mistral_api_key = os.getenv("MISTRAL_API_KEY")


    def create_vector_store(self):
        if os.path.exists(self.vector_db_path) and os.listdir(self.vector_db_path):
            st.info("Vector store already exists. Loading existing store...")
            self.vector_store = Chroma(persist_directory=self.vector_db_path, embedding_function=self.embeddings)
            return

        documents = []
        for root, _, files in os.walk(self.data_path):
            for file in files:
                file_path = os.path.join(root, file)
                if file.endswith(".pdf"):
                    loader = PyPDFLoader(file_path)
                elif file.endswith(".txt"):
                    loader = TextLoader(file_path)
                elif file.endswith(".docx"):
                    loader = Docx2txtLoader(file_path)
                elif file.endswith(".xlsx"):
                    loader = UnstructuredExcelLoader(file_path)
                elif file.endswith(".html") or file.endswith(".htm"):
                    loader = UnstructuredHTMLLoader(file_path)
                else:
                    st.warning(f"Skipping unsupported file type: {file}")
                    continue
                documents.extend(loader.load())

        if not documents:
            st.error(f"No supported documents found in {self.data_path}. Please upload some documents.")
            return

        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = text_splitter.split_documents(documents)

        self.vector_store = Chroma.from_documents(
            documents=chunks,
            embedding=self.embeddings,
            persist_directory=self.vector_db_path
        )
        st.success("Vector store created and saved successfully!")

    def set_llm_model(self, model_name):
        from langchain_openai import ChatOpenAI
        from langchain_anthropic import ChatAnthropic
        from langchain_groq import ChatGroq
        from langchain_mistralai import ChatMistralAI

        if model_name == "gpt-4o" or model_name == "gpt-3.5-turbo":
            if not self.openai_api_key:
                st.error("OpenAI API Key is not set in environment variables.")
                self.llm_model = None
                return
            self.llm_model = ChatOpenAI(model=model_name, api_key=self.openai_api_key)
        elif model_name == "claude-3-opus-20240229" or model_name == "claude-3-sonnet-20240229" or model_name == "claude-3-haiku-20240307":
            if not self.anthropic_api_key:
                st.error("Anthropic API Key is not set in environment variables.")
                self.llm_model = None
                return
            self.llm_model = ChatAnthropic(model=model_name, api_key=self.anthropic_api_key)
        elif model_name == "llama3-8b-8192" or model_name == "llama3-70b-8192" or model_name == "mixtral-8x7b-32768":
            if not self.groq_api_key:
                st.error("Groq API Key is not set in environment variables.")
                self.llm_model = None
                return
            self.llm_model = ChatGroq(model=model_name, api_key=self.groq_api_key)
        elif model_name == "mistral-large-latest" or model_name == "mistral-medium-latest" or model_name == "mistral-small-latest":
            if not self.mistral_api_key:
                st.error("Mistral API Key is not set in environment variables.")
                self.llm_model = None
                return
            self.llm_model = ChatMistralAI(model=model_name, api_key=self.mistral_api_key)
        else:
            st.error(f"Unsupported LLM model: {model_name}")
            self.llm_model = None

    def get_conversational_rag_chain(self):
        from langchain.chains import create_history_aware_retriever, create_retrieval_chain
        from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
        from langchain_core.messages import HumanMessage, AIMessage

        if not self.vector_store:
            st.error("Vector store is not initialized.")
            return None
        if not self.llm_model:
            st.error("LLM model is not set.")
            return None

        retriever = self.vector_store.as_retriever()

        # Contextualize question prompt
        contextualize_q_system_prompt = (
            "Given a chat history and the latest user question "
            "which might reference context in the chat history, "
            "formulate a standalone question which can be understood "
            "without the chat history. Do NOT answer the question, "
            "just reformulate it if necessary and otherwise return it as is."
        )
        contextualize_q_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", contextualize_q_system_prompt),
                MessagesPlaceholder("chat_history"),
                ("human", "{input}"),
            ]
        )
        history_aware_retriever = create_history_aware_retriever(
            self.llm_model, retriever, contextualize_q_prompt
        )

        # Answer question prompt
        qa_system_prompt = (
            "You are an assistant for question-answering tasks. "
            "Use the following pieces of retrieved context to answer the question. "
            "If you don't know the answer, just say that you don't know. "
            "Use three sentences maximum and keep the answer concise."
            "\n\n{context}"
        )
        qa_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", qa_system_prompt),
                MessagesPlaceholder("chat_history"),
                ("human", "{input}"),
            ]
        )
        rag_chain = create_retrieval_chain(history_aware_retriever, qa_prompt)
        return rag_chain

    def get_response(self, user_query, chat_history):
        from langchain_core.messages import HumanMessage, AIMessage # ensure these are imported if used here

        rag_chain = self.get_conversational_rag_chain()
        if not rag_chain:
            return "Error: RAG chain could not be created."

        response = rag_chain.invoke({"input": user_query, "chat_history": chat_history})
        return response['answer']

    def clear_vector_store(self):
        if os.path.exists(self.vector_db_path):
            try:
                shutil.rmtree(self.vector_db_path)
                st.success("Vector store cleared successfully!")
                self.vector_store = None
            except Exception as e:
                st.error(f"Error clearing vector store: {e}")
        else:
            st.info("No vector store found to clear.")


# --- initialize_app function (now that STARDocumentRAG is defined) ---
def initialize_app():
    # Initialize the RAG system
    if "rag_system" not in st.session_state:
        st.session_state.rag_system = STARDocumentRAG()
        st.session_state.rag_system.create_vector_store()

    # Initialize chat history for the session
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []


# --- Streamlit UI Components ---

# Main application logic
def main():
    st.set_page_config(page_title="Star Document RAG", layout="wide")
    st.title("Star Document Retrieval-Augmented Generation (RAG)")

    # Sidebar for configuration and actions
    with st.sidebar:
        st.header("Configuration")

        # LLM Model Selection
        llm_option = st.selectbox(
            "Choose LLM Model:",
            ("gpt-4o", "gpt-3.5-turbo", "claude-3-opus-20240229", "claude-3-sonnet-20240229", "claude-3-haiku-20240307", "llama3-8b-8192", "llama3-70b-8192", "mixtral-8x7b-32768", "mistral-large-latest", "mistral-medium-latest", "mistral-small-latest"),
            index=0 # Default to gpt-4o
        )
        if st.session_state.rag_system.llm_model is None or st.session_state.rag_system.llm_model.model_name != llm_option:
            st.session_state.rag_system.set_llm_model(llm_option)
            if st.session_state.rag_system.llm_model:
                st.success(f"LLM model set to {llm_option}")
            else:
                st.error(f"Failed to set LLM model to {llm_option}. Check API key.")
                st.stop() # Stop execution if LLM isn't set, prompting user to check keys

        if st.button("Rebuild Vector Store"):
            st.session_state.rag_system.clear_vector_store()
            st.session_state.rag_system.create_vector_store()
            st.session_state.chat_history = [] # Clear chat history on rebuild
            st.rerun() # Rerun to refresh the app state

        if st.button("Clear Chat History"):
            st.session_state.chat_history = []
            st.rerun()

    # Display chat history
    st.write("---")
    st.subheader("Conversation:")

    for message in st.session_state.chat_history:
        if isinstance(message, HumanMessage):
            with st.chat_message("user"):
                st.markdown(message.content)
        elif isinstance(message, AIMessage):
            with st.chat_message("assistant"):
                st.markdown(message.content)

    # User input
    user_query = st.chat_input("Ask a question about your documents...")

    if user_query:
        # Add user query to chat history
        st.session_state.chat_history.append(HumanMessage(content=user_query))
        with st.chat_message("user"):
            st.markdown(user_query)

        # Get response from RAG system
        with st.spinner("Getting response..."):
            ai_response = st.session_state.rag_system.get_response(user_query, st.session_state.chat_history)

        # Add AI response to chat history
        st.session_state.chat_history.append(AIMessage(content=ai_response))
        with st.chat_message("assistant"):
            st.markdown(ai_response)


# --- Application Entry Point ---
if __name__ == "__main__":
    initialize_app() # Call initialize_app early
    main()