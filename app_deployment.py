import warnings
# Suppress specific warnings from PyTorch's DataLoader when no GPU is present
warnings.filterwarnings("ignore", message=".*'pin_memory' argument is set as true but no accelerator is found.*")
#test 
import os
import sys
import shutil # Import shutil for clearing directory

# --- Fix for sqlite3 version incompatibility with ChromaDB ---
# This must be at the very top, before any other imports that might use sqlite3 (like chromadb)
try:
    __import__('pysqlite3')
    sys.modules['sqlite3'] = sys.modules.pop('pysqlite3')
except ImportError:
    pass # If pysqlite3-binary isn't available, allow the default sqlite3 import to happen.
# --- End sqlite3 fix ---

# --- Force PyTorch to use CPU (essential for environments without a GPU) ---
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import torch
# Workaround for Streamlit-Torch incompatibility (must be placed before other torch-related imports)
try:
    torch.classes.__path__ = []
except AttributeError:
    pass
torch.set_default_device('cpu')
# -------------------------------------------------------------------------

import streamlit as st
from pathlib import Path
from dotenv import load_dotenv # Assuming you want to load env vars
from langchain_community.document_loaders import PyPDFLoader, TextLoader, Docx2txtLoader, UnstructuredExcelLoader, UnstructuredHTMLLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import SentenceTransformerEmbeddings # Use this as per requirements.txt
from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

# --- IMPORTS FOR MULTIPLE LLM PROVIDERS ---
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_mistralai import ChatMistralAI
# ---------------------------------------------

# Load environment variables early
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="STAR Detector Run Control AI Assistant",
    page_icon="⭐⭐⭐⭐",
    layout="wide",
    initial_sidebar_state="expanded"
)

class STARDocumentRAG:
    def __init__(self, vector_db_path: str = "./vector_db", data_path: str = "./star_docs"):
        # Use /tmp for writable paths in cloud environments
        self.vector_db_path = os.path.join("/tmp", os.path.basename(vector_db_path))
        self.data_path = Path(data_path)
        self.collection_name = "star_detector_docs"
        self.client = None # Will be initialized in create_vector_store
        self.collection = None
        self.embeddings = None
        self.llm_model = None

        # Initialize embedding model (needed for creating and querying)
        if 'embedder' not in st.session_state:
            print("--- INFO: Loading embedding model (all-MiniLM-L6-v2)... ---")
            with st.spinner("Loading embedding model..."):
                # Use SentenceTransformerEmbeddings from langchain_community
                st.session_state.embedder = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")
            print("--- INFO: Embedding model loaded. ---")
        self.embeddings = st.session_state.embedder

        # Get API keys from environment variables
        self.openai_api_key = os.getenv("OPENAI_API_KEY")
        self.anthropic_api_key = os.getenv("ANTHROPIC_API_KEY")
        self.groq_api_key = os.getenv("GROQ_API_KEY")
        self.mistral_api_key = os.getenv("MISTRAL_API_KEY")

    def create_vector_store(self):
        """
        Creates or loads the vector store.
        If the database directory exists and is populated, it loads it.
        Otherwise, it ingests documents from self.data_path.
        """
        self.client = chromadb.Client()
        print(f"--- INFO: Initialized ChromaDB client at: {self.vector_db_path} ---")

        # Try to get existing collection.
        try:
            self.collection = self.client.get_collection(self.collection_name)
            print(f"--- INFO: Retrieved existing ChromaDB collection: {self.collection_name} ---")
            if self.collection.count() > 0:
                st.success(f"Vector store loaded with {self.collection.count()} documents.")
                return # Exit if collection exists and has documents
            else:
                print("--- INFO: Existing ChromaDB collection is empty. Proceeding to ingest documents. ---")
        except Exception:
            # Collection does not exist, or could not be accessed. Proceed to create it.
            print("--- INFO: ChromaDB collection not found or accessible. Creating a new one. ---")
            self.collection = self.client.create_collection(self.collection_name) # Create an empty one to start

        # If we reach here, the collection is either newly created or existed but was empty.
        # So, we need to load documents from the source directory.
        st.info("No documents found in the vector store. Building from source documents...")
        self._ingest_documents_from_source_dir()

    def _ingest_documents_from_source_dir(self):
        """
        Loads documents from the data_path, splits them, and adds them to ChromaDB.
        """
        documents = []
        if not self.data_path.exists():
            st.error(f"Source document directory '{self.data_path}' not found!")
            print(f"--- ERROR: Source document directory '{self.data_path}' not found! ---")
            return

        for root, _, files in os.walk(self.data_path):
            for file in files:
                file_path = os.path.join(root, file)
                loader = None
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
                    st.warning(f"Skipping unsupported file type: {file_path}")
                    continue

                if loader:
                    try:
                        documents.extend(loader.load())
                        print(f"--- INFO: Loaded {file_path} ---")
                    except Exception as e:
                        st.error(f"Error loading {file_path}: {e}")
                        print(f"--- ERROR: Failed to load {file_path}: {e} ---")

        if not documents:
            st.error(f"No supported documents found in {self.data_path}. Please ensure documents are in this directory and try again.")
            print(f"--- ERROR: No supported documents found in {self.data_path}. ---")
            return

        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=2000,  # larger chunks
            chunk_overlap=100,  # less overlap
            separators=["\n\n", "\n", ".", "!", "?", ",", " ", ""]
        )
        chunks = self.text_splitter.split_documents(documents)
        print(f"--- INFO: Split {len(documents)} documents into {len(chunks)} chunks. ---")

        # Add chunks to the collection
        if chunks:
            # Clear existing collection before adding new chunks if it wasn't empty
            # This logic should be handled by create_vector_store's initial count check.
            # However, if we're explicitly rebuilding, ensure it's fresh.
            if self.collection.count() > 0:
                print(f"--- WARNING: Collection had {self.collection.count()} documents. Clearing before re-ingestion. ---")
                self.client.delete_collection(name=self.collection_name)
                self.collection = self.client.create_collection(self.collection_name)

            try:
                # Convert Document objects to format suitable for add
                ids = [f"chunk_{i}" for i in range(len(chunks))]
                docs_content = [chunk.page_content for chunk in chunks]
                metadatas = [chunk.metadata for chunk in chunks]

                batch_size = 32  # smaller batches if memory is tight
                for i in range(0, len(docs_content), batch_size):
                    self.collection.add(
                        documents=docs_content[i:i+batch_size],
                        metadatas=metadatas[i:i+batch_size],
                        ids=ids[i:i+batch_size]
                    )
                self.client.persist() # Ensure changes are written to disk
                st.success(f"Vector store built with {self.collection.count()} documents!")
                print(f"--- INFO: Vector store built with {self.collection.count()} documents. ---")
            except Exception as e:
                st.error(f"Error adding documents to ChromaDB: {e}")
                print(f"--- ERROR: Failed to add documents to ChromaDB: {e} ---")
        else:
            st.warning("No chunks generated from documents. Vector store remains empty.")
            print("--- WARNING: No chunks generated. ---")

    def set_llm_model(self, provider_name: str, model_name: str):
        temperature = 0.3
        if provider_name == "Groq":
            if not self.groq_api_key:
                st.error("Groq API Key is not set in environment variables or sidebar.")
                self.llm_model = None
                return
            self.llm_model = ChatGroq(api_key=self.groq_api_key, model_name=model_name, temperature=temperature)
        elif provider_name == "OpenAI":
            if not self.openai_api_key:
                st.error("OpenAI API Key is not set in environment variables or sidebar.")
                self.llm_model = None
                return
            self.llm_model = ChatOpenAI(api_key=self.openai_api_key, model_name=model_name, temperature=temperature)
        elif provider_name == "Anthropic":
            if not self.anthropic_api_key:
                st.error("Anthropic API Key is not set in environment variables or sidebar.")
                self.llm_model = None
                return
            self.llm_model = ChatAnthropic(api_key=self.anthropic_api_key, model_name=model_name, temperature=temperature)
        elif provider_name == "Mistral AI":
            if not self.mistral_api_key:
                st.error("Mistral AI API Key is not set in environment variables or sidebar.")
                self.llm_model = None
                return
            self.llm_model = ChatMistralAI(api_key=self.mistral_api_key, model_name=model_name, temperature=temperature)
        else:
            st.error(f"LLM provider '{provider_name}' not supported.")
            self.llm_model = None

        if self.llm_model:
            print(f"--- INFO: LLM model set to {model_name} via {provider_name} ---")

    def get_conversational_rag_chain(self):
        # This part of the code assumes llm_model and vector_store (via self.collection and client) are initialized.
        if not self.collection:
            st.error("Vector store is not initialized or accessible.")
            return None
        if not self.llm_model:
            st.error("LLM model is not set.")
            return None

        # ChromaDB as_retriever directly uses the client and collection
        retriever = Chroma(
            client=self.client,
            collection_name=self.collection_name,
            embedding_function=self.embeddings,
            persist_directory=self.vector_db_path
        ).as_retriever()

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
            "You are an expert assistant for the STAR detector at RHIC. "
            "Use the following pieces of retrieved context to answer the question. "
            "If the context doesn't contain enough information, state that clearly and concisely. "
            "Limit your answer to three sentences max, and keep it concise and factual."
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
        rag_chain = self.get_conversational_rag_chain()
        if not rag_chain:
            return "Error: RAG chain could not be created."

        try:
            # Langchain chat history messages are expected as HumanMessage/AIMessage objects
            formatted_chat_history = []
            for msg in chat_history:
                if msg["role"] == "user":
                    formatted_chat_history.append(HumanMessage(content=msg["content"]))
                elif msg["role"] == "assistant":
                    formatted_chat_history.append(AIMessage(content=msg["content"]))

            response = rag_chain.invoke({"input": user_query, "chat_history": formatted_chat_history})
            return response['answer']
        except Exception as e:
            st.error(f"Error generating response: {e}")
            print(f"--- ERROR: Error generating response with RAG chain: {e} ---")
            return "An error occurred while generating the response."


    def search_documents(self, query: str, n_results: int = 5):
        """Search for relevant documents"""
        if not self.collection:
            st.error("Vector store collection is not initialized.")
            return None

        try:
            results = self.collection.query(
                query_texts=[query],
                n_results=n_results,
                include=['documents', 'metadatas']
            )
            return results
        except Exception as e:
            st.error(f"Search error: {e}")
            print(f"--- ERROR: Search failed: {e} ---")
            return None

    def get_stats(self) -> dict:
        """Get database statistics"""
        if not self.collection:
            return {'total_chunks': 0}
        try:
            count = self.collection.count()
            return {'total_chunks': count}
        except Exception as e:
            print(f"--- ERROR: Failed to get ChromaDB stats: {e} ---")
            return {'total_chunks': 0}

    def clear_database(self):
        """Clears all data from the ChromaDB collection (safe for cloud to rebuild)"""
        if os.path.exists(self.vector_db_path):
            try:
                shutil.rmtree(self.vector_db_path)
                st.success("Vector store cleared successfully (on this instance). Will rebuild from source documents on next run.")
                print(f"--- INFO: Vector store directory '{self.vector_db_path}' cleared. ---")
                # Re-initialize collection after clearing
                self.client = chromadb.Client()
                self.collection = self.client.create_collection(self.collection_name)
            except Exception as e:
                st.error(f"Error clearing vector store directory: {e}")
                print(f"--- ERROR: Failed to clear vector store directory: {e} ---")
        else:
            st.info("No vector store directory found to clear.")
            print("--- INFO: No vector store directory found to clear. ---")


def main():
    if 'rag_system' not in st.session_state:
        st.session_state.rag_system = STARDocumentRAG(
            vector_db_path="./star_docs_db_chroma", # This will be remapped to /tmp/star_docs_db_chroma
            data_path="./star_docs"
        )
        with st.spinner("Initializing document database..."):
            st.session_state.rag_system.create_vector_store()

    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []

    st.title("⭐ STAR Detector Run Control AI Assistant")
    st.markdown("*Ask about the STAR detector run control system or any alarm response*")

    with st.sidebar:
        st.header("🔧 Configuration")

        llm_provider = st.selectbox(
            "Select LLM Provider",
            ["Groq", "OpenAI", "Anthropic", "Mistral AI"],
            index=0 # Default to Groq
        )
        st.session_state.llm_provider = llm_provider

        available_models = []
        if llm_provider == "Groq":
            available_models = ["mixtral-8x7b-32768", "llama3-8b-8192", "llama3-70b-8192"]
        elif llm_provider == "OpenAI":
            available_models = ["gpt-3.5-turbo", "gpt-4o-mini", "gpt-4o", "gpt-4-turbo"]
        elif llm_provider == "Anthropic":
            available_models = ["claude-3-haiku-20240307", "claude-3-sonnet-20240229", "claude-3-opus-20240229"]
        elif llm_provider == "Mistral AI":
            available_models = ["mistral-7b-instruct", "mistral-small-latest", "mistral-large-latest"]

        # Ensure selected_model is always one of the available models for the current provider
        if 'selected_model' not in st.session_state or st.session_state.selected_model not in available_models:
             st.session_state.selected_model = available_models[0] if available_models else None

        selected_model = st.selectbox(
            "Select Model",
            options=available_models,
            index=available_models.index(st.session_state.selected_model) if st.session_state.selected_model in available_models else 0,
            format_func=lambda x: x
        )
        st.session_state.selected_model = selected_model

        # Update LLM model in rag_system based on selection
        if st.session_state.rag_system.llm_model is None or \
           (st.session_state.rag_system.llm_model.model_name if hasattr(st.session_state.rag_system.llm_model, 'model_name') else '') != selected_model or \
           (st.session_state.rag_system.llm_model.provider_name if hasattr(st.session_state.rag_system.llm_model, 'provider_name') else '') != llm_provider:
            st.session_state.rag_system.set_llm_model(llm_provider, selected_model)
            if st.session_state.rag_system.llm_model:
                st.success(f"LLM model set to {selected_model} via {llm_provider}")
            else:
                st.error(f"Failed to set LLM model. Check API key for {llm_provider}.")
                st.stop() # Stop execution if LLM isn't set, prompting user to check keys


        api_keys = {}
        # Ensure API keys are populated from session_state for persistence, or from os.getenv
        # This part ensures API keys are retained even on rerun
        st.session_state.groq_api_key = st.text_input("Groq API Key", type="password", value=st.session_state.get('groq_api_key', os.getenv('GROQ_API_KEY', '')), help="Get your free API key from https://console.groq.com/")
        st.session_state.openai_api_key = st.text_input("OpenAI API Key", type="password", value=st.session_state.get('openai_api_key', os.getenv('OPENAI_API_KEY', '')), help="Get your API key from https://platform.openai.com/account/api-keys")
        st.session_state.anthropic_api_key = st.text_input("Anthropic API Key", type="password", value=st.session_state.get('anthropic_api_key', os.getenv('ANTHROPIC_API_KEY', '')), help="Get your API key from https://console.anthropic.com/settings/keys")
        st.session_state.mistral_api_key = st.text_input("Mistral AI API Key", type="password", value=st.session_state.get('mistral_api_key', os.getenv('MISTRAL_API_KEY', '')), help="Get your API key from https://console.mistral.ai/api-keys/")

        st.session_state.rag_system.groq_api_key = st.session_state.groq_api_key
        st.session_state.rag_system.openai_api_key = st.session_state.openai_api_key
        st.session_state.rag_system.anthropic_api_key = st.session_state.anthropic_api_key
        st.session_state.rag_system.mistral_api_key = st.session_state.mistral_api_key


        st.divider()

        st.header("📚 Document Management")

        # This button now correctly clears the *current instance's* DB and forces a rebuild from source
        if st.button("Clear & Re-ingest Documents from Source Folder"):
            st.session_state.rag_system.clear_database() # This clears the /tmp/db
            st.session_state.rag_system.create_vector_store() # This rebuilds from ./star_docs
            st.session_state.chat_history = [] # Clear chat history on rebuild
            st.rerun() # Rerun to refresh the app state

        st.subheader("Upload New Documents (Not for Persistent Storage)")
        uploaded_files = st.file_uploader(
            "Upload additional documents (these are for this session only, not for permanent DB changes)",
            accept_multiple_files=True,
            type=['pdf', 'txt', 'md', 'docx', 'xlsx', 'html'],
            help="Upload functionality can add documents temporarily to this session's vector store, but they are not saved persistently."
        )
        if uploaded_files:
            # Here, you would need to implement a function to ingest these uploaded files
            # into the current session's ChromaDB instance.
            # This is complex as it requires loading, splitting, and adding to the existing collection.
            st.warning("Manual upload of documents is not fully implemented for dynamic ingestion in this version. Please rely on `star_docs` folder.")

        st.divider()

        st.header("📊 Database Info")
        stats = st.session_state.rag_system.get_stats()
        st.metric("Total Document Chunks", stats['total_chunks'])

        if st.button("Clear Chat History"):
            st.session_state.chat_history = []
            st.rerun()

        st.header("🔍 Search Settings")

        num_results = st.slider("Number of results to retrieve", 1, 10, 5)
        st.session_state.num_results = num_results

    st.header("💬 Use this for high level run control questions but DOUBLE CHECK with the manual")

    # Remove the problematic warning, as `create_vector_store` now handles ingestion
    # if 'rag_system' in st.session_state and st.session_state.rag_system.get_stats()['total_chunks'] == 0:
    #     st.warning(
    #         "⚠️ No documents found in the database. "
    #         "Please ensure you have **pre-processed your documents locally** "
    #         "and **uploaded the `star_docs_db_chroma` folder** to your deployment."
    #     )

    user_query = st.chat_input("Ask me about the STAR detector run control system or any alarm response")

    if user_query:
        st.session_state.chat_history.append({"role": "user", "content": user_query})

        if not st.session_state.rag_system.llm_model: # Use the LLM model from the rag_system
            st.session_state.chat_history.append({"role": "assistant", "content": "Cannot generate response: LLM client not initialized due to missing API key."})
            st.rerun()
            return

        # Check if vector store is actually populated before searching
        if st.session_state.rag_system.get_stats()['total_chunks'] == 0:
            st.session_state.chat_history.append({
                "role": "assistant",
                "content": "I cannot answer as the document database is empty. Please ensure documents are in the `star_docs` folder and re-ingest."
            })
            st.rerun()
            return

        with st.spinner("Searching documentation..."):
            search_results = st.session_state.rag_system.search_documents(
                user_query,
                n_results=st.session_state.num_results
            )

        if search_results and search_results['documents'] and search_results['documents'][0]:
            context_chunks = []
            for i, doc_content in enumerate(search_results['documents'][0]):
                metadata = search_results['metadatas'][0][i]
                context_chunks.append({
                    'document': doc_content,
                    'metadata': metadata
                })

            with st.spinner("Generating response..."):
                # Use the LLM client directly from the rag_system
                response = generate_response(st.session_state.rag_system.llm_model, user_query, context_chunks)

            if response:
                st.session_state.chat_history.append({"role": "assistant", "content": response})
        else:
            st.session_state.chat_history.append({
                "role": "assistant",
                "content": "I couldn't find relevant information in the uploaded documents. Please check if the documents contain information related to your query, or if the database was pre-populated correctly."
            })
        st.rerun()

    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.write(message["content"])

    if 'search_results' in locals() and search_results and search_results.get('documents') and search_results['documents'][0]:
        with st.expander("📄 Retrieved Documents", expanded=False):
            for i, doc_content in enumerate(search_results['documents'][0]):
                metadata = search_results['metadatas'][0][i]
                st.write(f"**Source:** {metadata.get('source_file', 'Unknown')}")
                st.write(f"**Content Preview:** {doc_content[:300]}...")
                st.divider()
    elif 'search_results' in locals() and search_results and (not search_results.get('documents') or not search_results['documents'][0]):
        with st.expander("📄 Retrieved Documents", expanded=False):
            st.write("No documents were retrieved for the last query.")

    st.sidebar.divider()

if __name__ == "__main__":
    main()