import warnings
# Suppress specific warnings, e.g., from SentenceTransformers on MPS
warnings.filterwarnings("ignore", message="'pin_memory' argument is set as true but not supported on MPS now, then device pinned memory won't be used.")
#test 

import os
import sys

import streamlit as st
from pathlib import Path
import chromadb
from sentence_transformers import SentenceTransformer
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.docstore.document import Document
import uuid
import time

# --- IMPORTS FOR DOCLING ---
from docling.document_converter import DocumentConverter
# -----------------------------

# --- IMPORTS FOR MULTIPLE LLM PROVIDERS ---
# Note: You need to install these packages via pip if you haven't already:
# pip install langchain-groq langchain-openai langchain-anthropic langchain-mistralai
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_mistralai import ChatMistralAI
from langchain_google_genai import ChatGoogleGenerativeAI
# ---------------------------------------------


# Page configuration
st.set_page_config(
    page_title="STAR Detector Run Control AI Assistant",
    page_icon="⭐⭐⭐⭐",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Text splitter (retained from original LangChain setup)
from langchain.text_splitter import RecursiveCharacterTextSplitter


class STARDocumentRAG:
    def __init__(self, db_path: str, doc_dir: str):
        # --- LOCAL db_path: For local execution, use the provided db_path directly ---
        # This means the database will be created in your project directory (e.g., ./star_docs_db_chroma)
        print(f"--- INFO: Initializing ChromaDB at local path: {db_path} ---")
        self.client = chromadb.PersistentClient(path=db_path)
        # --- END LOCAL db_path ---

        self.collection_name = "star_detector_docs"

        # Create or get collection
        try:
            self.collection = self.client.create_collection(self.collection_name)
            print(f"--- INFO: Created new ChromaDB collection: {self.collection_name} ---")
        except Exception as e:
            # If collection exists, get it. Handle other errors too.
            print(f"--- INFO: Collection '{self.collection_name}' already exists or error accessing: {e}. Attempting to get existing. ---")
            self.collection = self.client.get_collection(self.collection_name)
            # You might want to raise 'e' here if it's not a 'collection already exists' error

        # Initialize embedding model with caching
        if 'embedder' not in st.session_state:
            print("--- INFO: Loading embedding model (all-MiniLM-L6-v2)... ---")
            with st.spinner("Loading embedding model..."):
                from sentence_transformers import SentenceTransformer
                st.session_state.embedder = SentenceTransformer('all-MiniLM-L6-v2', device='cpu')
            print("--- INFO: Embedding model loaded. ---")

        self.embedder = st.session_state.embedder

        # Text splitter
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            separators=["\n\n", "\n", ".", "!", "?", ",", " ", ""]
        )
        self.doc_dir = Path(doc_dir)

        # --- Initialize Docling Converter ---
        print("--- INFO: Initializing Docling DocumentConverter... ---")
        self.docling_converter = DocumentConverter()
        print("--- INFO: Docling DocumentConverter initialized. ---")
        # ----------------------------------

        # Automatically load documents on initialization if the collection is empty
        if self.collection.count() == 0:
            print(f"--- INFO: ChromaDB collection count is 0. Attempting to load from '{self.doc_dir}'... ---")
            st.info(f"No documents found in database. Attempting to load from '{self.doc_dir}'...")
            self.load_documents_from_directory()
        else:
            print(f"--- INFO: ChromaDB collection already has {self.collection.count()} documents. Skipping initial load from directory. ---")

    def _process_file_with_docling(self, file_path_str: str, original_filename: str) -> list[Document]:
        print(f"--- INFO: _process_file_with_docling called for: {original_filename} ---")
        try:
            print(f"--- INFO: Docling converting {original_filename} ({file_path_str})... ---")
            docling_result = self.docling_converter.convert(file_path_str)
            if not docling_result or not hasattr(docling_result, 'document') or not docling_result.document:
                print(f"--- WARNING: Docling returned empty or invalid document for {original_filename} ---")
                return []

            print(f"--- INFO: Docling conversion complete for {original_filename}. Exporting to Markdown... ---")
            markdown_content = docling_result.document.export_to_markdown()
            print(f"--- INFO: Markdown export complete for {original_filename}. Content length: {len(markdown_content)} ---")

            lc_document = Document(
                page_content=markdown_content,
                metadata={
                    "source_file": original_filename,
                    "file_type": Path(original_filename).suffix.lower(),
                    "subsystem": self._extract_subsystem(original_filename),
                }
            )
            print(f"--- INFO: Created LangChain Document for {original_filename}. ---")
            return [lc_document]

        except Exception as e:
            st.error(f"Error processing {original_filename} with Docling: {e}")
            print(f"--- ERROR: Docling processing failed for {original_filename}: {e} ---")
            return []

    def load_documents_from_directory(self):
        print(f"--- INFO: Starting load_documents_from_directory from {self.doc_dir} ---")
        if not self.doc_dir.exists():
            st.warning(f"Document directory '{self.doc_dir}' does not exist. Please create it and place your documents inside.")
            print(f"--- WARNING: Document directory {self.doc_dir} does not exist. ---")
            return 0

        processed_count = 0
        all_chunks = []

        supported_extensions = ['.pdf', '.txt', '.md', '.docx', '.xlsx', '.html']

        found_files = [f for f in self.doc_dir.iterdir() if f.is_file() and f.suffix.lower() in supported_extensions]
        if not found_files:
            print(f"--- WARNING: No supported files found in directory {self.doc_dir}. ---")
            st.warning(f"No supported documents found in directory '{self.doc_dir}'.")
            return 0

        for file_path in found_files:
            print(f"--- INFO: Found supported file: {file_path.name} ---")
            documents = self._process_file_with_docling(str(file_path), file_path.name)
            if documents:
                print(f"--- INFO: Docling returned {len(documents)} document(s) for {file_path.name}. Splitting into chunks... ---")
                chunks = self.text_splitter.split_documents(documents)
                print(f"--- INFO: Split {file_path.name} into {len(chunks)} chunks. ---")
                all_chunks.extend(chunks)
                processed_count += 1
            else:
                print(f"--- WARNING: No LangChain Documents returned from Docling for {file_path.name}. ---")

        if all_chunks:
            print(f"--- INFO: All files processed. Total chunks to store: {len(all_chunks)}. Storing chunks... ---")
            self._store_chunks(all_chunks)
            st.success(f"Successfully processed {len(all_chunks)} document chunks from {processed_count} files in '{self.doc_dir}' using Docling!")
            print(f"--- INFO: Document loading complete. {len(all_chunks)} chunks stored. ---")
        elif processed_count > 0:
            st.warning(f"Processed {processed_count} files from '{self.doc_dir}', but no chunks were extracted (possibly due to empty files or very small content).")
            print(f"--- WARNING: Processed files, but no chunks extracted. ---")
        else:
            pass # No files found, warning already shown.

        return len(all_chunks)

    def _store_chunks(self, chunks: list[Document]):
        print(f"--- INFO: Starting _store_chunks for {len(chunks)} chunks. ---")
        texts = [chunk.page_content for chunk in chunks]
        metadatas = [chunk.metadata for chunk in chunks]
        ids = [str(uuid.uuid4()) for _ in chunks]

        print(f"--- INFO: Encoding {len(texts)} texts into embeddings... ---")
        # Ensure that ChromaDB's client is configured to use the embedder
        # if not using query_embeddings directly. For simplicity, we embed here.
        embeddings = self.embedder.encode(texts).tolist()
        print(f"--- INFO: Embeddings created. ---")

        batch_size = 100
        for i in range(0, len(texts), batch_size):
            end_idx = min(i + batch_size, len(texts))
            print(f"--- INFO: Adding batch {i // batch_size + 1} to ChromaDB ({i}-{end_idx})... ---")
            self.collection.add(
                documents=texts[i:end_idx],
                embeddings=embeddings[i:end_idx], # Using pre-computed embeddings
                metadatas=metadatas[i:end_idx],
                ids=ids[i:end_idx]
            )
            print(f"--- INFO: Batch {i // batch_size + 1} added. ---")
        print(f"--- INFO: All chunks stored successfully in ChromaDB. Current collection count: {self.collection.count()} ---")

    # Modified search_documents to remove subsystem_filter and use query_texts
    def search_documents(self, query: str, n_results: int = 5):
        """Search for relevant documents"""
        # If your ChromaDB collection was initialized with an embedding function,
        # it can embed query_texts itself. If not, you'd convert query to embedding here.
        # Assuming embedding function is set during collection creation if required.
        try:
            results = self.collection.query(
                query_texts=[query], # Using query_texts directly
                n_results=n_results,
                include=['documents', 'metadatas'] # Ensure these are included
            )
            return results
        except Exception as e:
            st.error(f"Search error: {e}")
            return None

    def get_stats(self) -> dict:
        """Get database statistics"""
        try:
            count = self.collection.count()
            return {'total_chunks': count}
        except Exception as e:
            print(f"--- ERROR: Failed to get ChromaDB stats: {e} ---")
            return {'total_chunks': 0}

    def clear_database(self):
        """Clears all data from the ChromaDB collection"""
        print("--- INFO: Attempting to clear database... ---")
        try:
            # Delete and recreate collection to ensure it's empty and clean
            self.client.delete_collection(name=self.collection_name)
            self.collection = self.client.create_collection(self.collection_name)
            st.success("Database cleared successfully!")
            print("--- INFO: Database cleared successfully. ---")
        except Exception as e:
            st.error(f"Error clearing database: {e}")
            print(f"--- ERROR: Failed to clear database: {e} ---")

    def _extract_subsystem(self, filename: str) -> str:
        """
        Extracts a subsystem name from the filename.
        You can customize this logic based on your naming conventions.
        """
        filename_lower = filename.lower()
        if "bemc" in filename_lower:
            return "BEMC"
        elif "tpc" in filename_lower:
            return "TPC"
        elif "tof" in filename_lower:
            return "TOF"
        elif "trigger" in filename_lower or "daq" in filename_lower:
            return "TRIGGER"
        # Add more conditions for other subsystems as needed
        # elif "emc" in filename_lower: return "EMC"
        # elif "ftpc" in filename_lower: return "FTPC"
        # etc.
        else:
            return "GENERAL" # Default if no specific subsystem is identified


def initialize_llm_client(provider_name: str, api_key: str, model_name: str, temperature: float = 0.3):
    if provider_name == "OpenAI":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(openai_api_key=api_key, model_name=model_name, temperature=temperature)
    elif provider_name == "Anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(anthropic_api_key=api_key, model_name=model_name, temperature=temperature)
    elif provider_name == "Mistral AI":
        from langchain_mistralai import ChatMistralAI
        return ChatMistralAI(mistral_api_key=api_key, model_name=model_name, temperature=temperature)
    elif provider_name == "Google Gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        # Google Gemini uses GOOGLE_API_KEY env var, not direct param
        os.environ["GOOGLE_API_KEY"] = api_key
        return ChatGoogleGenerativeAI(model=model_name, temperature=temperature)
    else:
        return None

def generate_response(llm_client, query: str, context_chunks: list[dict]):
    """Generate response using the selected LLM client"""
    # context_chunks is expected to be a list of dictionaries with 'document' and 'metadata' keys
    context = "\n\n".join([
        f"Source: {chunk['metadata']['source_file']}\n{chunk['document']}"
        for chunk in context_chunks
    ])

    prompt = f"""You are an expert assistant for the STAR detector at RHIC. Use the provided documentation context to answer questions accurately and comprehensively.

Context from STAR documentation:
{context}

Question: {query}

Instructions:
- Answer based primarily on the provided context
- If the context doesn't contain enough information, say so clearly
- Include relevant technical details and specifications
- Mention source documents when referencing specific information
- Use proper physics and detector terminology

Answer:"""

    try:
        # LangChain LLM clients typically use .invoke with a string input or a list of messages
        # The provided prompt is a string, so directly passing it as input is appropriate.
        response_obj = llm_client.invoke(
            input=prompt # Use 'input' for direct string prompts
        )
        return response_obj.content
    except Exception as e:
        st.error(f"Error generating response: {e}")
        return None

def main():
    if 'rag_system' not in st.session_state:
        st.session_state.rag_system = STARDocumentRAG(
            db_path="./star_docs_db_chroma", # Local path for ChromaDB
            doc_dir="./star_docs" # Directory where your source documents are
        )

    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []

    st.title("⭐ STAR Detector Run Control AI Assistant")
    st.markdown("*Ask about the STAR detector run control system or any alarm response*")

    with st.sidebar:
        st.header("🔧 Configuration")

        llm_provider = st.selectbox(
            "Select LLM Provider",
            ["OpenAI", "Anthropic", "Mistral AI", "Google Gemini"]
        )
        st.session_state.llm_provider = llm_provider

        # Define available models based on selected provider
        available_models = []
        if llm_provider == "OpenAI":
            available_models = ["gpt-4o", "gpt-4-turbo", "gpt-4o-mini", "gpt-3.5-turbo"]
        elif llm_provider == "Anthropic":
            available_models = ["claude-3-opus-20240229", "claude-3-sonnet-20240229", "claude-3-haiku-20240307"]
        elif llm_provider == "Mistral AI":
            available_models = ["mistral-large-latest", "mistral-medium-latest", "mistral-small-latest"]
        elif llm_provider == "Google Gemini":
            available_models = ["gemini-2.0-flash", "gemini-2.5-pro-preview-03-25", "gemini-2.5-flash-preview-04-17"]

        selected_model = st.selectbox(
            "Select Model",
            options=available_models,
            # Set default value if it exists, otherwise use the first available model
            # This logic tries to preserve selection across reruns or defaults to first
            index=available_models.index(st.session_state.get('selected_model', available_models[0] if available_models else None)) if available_models and st.session_state.get('selected_model') in available_models else (0 if available_models else None),
            format_func=lambda x: x # Display full model name
        )
        st.session_state.selected_model = selected_model # Store in session state

        api_keys = {}
        # Using st.session_state to persist API keys across reruns, as text_input doesn't retain its value automatically on every rerun.
        # This keeps the entered key visible and usable.
        if llm_provider == "OpenAI":
            api_keys['openai_api_key'] = st.text_input(
                "OpenAI API Key", type="password",
                value=st.session_state.get('openai_api_key', ''),
                help="Get your API key from https://platform.openai.com/account/api-keys"
            )
            st.session_state.openai_api_key = api_keys['openai_api_key']

            # Only validate if the key changed or not validated yet
            if 'openai_key_valid' not in st.session_state or st.session_state.get('last_validated_key', '') != api_keys['openai_api_key']:
                st.session_state.openai_key_valid = False
                if api_keys['openai_api_key']:
                    try:
                        import openai
                        openai.api_key = api_keys['openai_api_key']
                        openai.models.list()
                        st.success("OpenAI API key is valid.")
                        st.session_state.openai_key_valid = True
                    except Exception as e:
                        st.error(f"OpenAI API key invalid or not working: {e}")
                st.session_state.last_validated_key = api_keys['openai_api_key']
            else:
                if st.session_state.openai_key_valid:
                    st.success("OpenAI API key is valid.")
                else:
                    st.warning("You can still use the rest of the app, but OpenAI features will not work until a valid API key is provided.")
        elif llm_provider == "Anthropic":
            api_keys['anthropic_api_key'] = st.text_input(
                "Anthropic API Key", type="password",
                value=st.session_state.get('anthropic_api_key', ''),
                help="Get your API key from https://console.anthropic.com/settings/keys"
            )
            st.session_state.anthropic_api_key = api_keys['anthropic_api_key']
            # Validate Anthropic API Key
            if api_keys['anthropic_api_key']:
                try:
                    import anthropic
                    client = anthropic.Anthropic(api_key=api_keys['anthropic_api_key'])
                    _ = client.messages.create(model="claude-3-haiku-20240307", max_tokens=1, messages=[{"role": "user", "content": "Hello"}])
                    st.success("Anthropic API key is valid.")
                except Exception as e:
                    st.error(f"Anthropic API key invalid or not working: {e}")
        elif llm_provider == "Mistral AI":
            api_keys['mistral_api_key'] = st.text_input(
                "Mistral AI API Key", type="password",
                value=st.session_state.get('mistral_api_key', ''),
                help="Get your API key from https://console.mistral.ai/api-keys/"
            )
            st.session_state.mistral_api_key = api_keys['mistral_api_key']
            # Validate Mistral AI API Key
            if api_keys['mistral_api_key']:
                try:
                    import requests
                    headers = {"Authorization": f"Bearer {api_keys['mistral_api_key']}"}
                    resp = requests.get("https://api.mistral.ai/v1/models", headers=headers, timeout=10)
                    if resp.status_code == 200:
                        st.success("Mistral AI API key is valid.")
                    else:
                        st.error(f"Mistral AI API key invalid or not working: {resp.text}")
                except Exception as e:
                    st.error(f"Mistral AI API key invalid or not working: {e}")
        elif llm_provider == "Google Gemini":
            api_keys['google_api_key'] = st.text_input(
                "Google Gemini API Key", type="password",
                value=st.session_state.get('google_api_key', ''),
                help="Get your API key from https://makersuite.google.com/app/apikey"
            )
            st.session_state.google_api_key = api_keys['google_api_key']
            # Validate Google Gemini API Key
            if api_keys['google_api_key']:
                try:
                    import os
                    os.environ["GOOGLE_API_KEY"] = api_keys['google_api_key']
                    from langchain_google_genai import ChatGoogleGenerativeAI
                    llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash", temperature=0.3)
                    _ = llm.invoke(input="Hello", max_tokens=1)
                    st.success("Google Gemini API key is valid.")
                except Exception as e:
                    st.error(f"Google Gemini API key invalid or not working: {e}")

        st.divider()

        st.header("Document Management")

        # Reload Documents from Directory (Clear & Re-ingest)
        if st.button("Reload Documents from Directory (Clear & Re-ingest)"):
            st.session_state.rag_system.clear_database()
            st.session_state.rag_system.load_documents_from_directory()
            st.session_state.chat_history = []
            st.rerun() # Changed from experimental_rerun()

        st.subheader("Or Upload New Documents (for this session)")
        uploaded_files = st.file_uploader(
            "Upload additional documents (will be added to existing DB)",
            accept_multiple_files=True,
            type=['pdf', 'txt', 'md', 'docx', 'xlsx', 'html'],
            help="Upload PDF, TXT, MD, DOCX, XLSX, or HTML files"
        )

        if uploaded_files and st.button("Process Uploaded Documents"):
            with st.spinner("Processing uploaded documents..."):
                # Your STARDocumentRAG class currently does not have an 'upload_documents' method
                # that processes Streamlit's UploadedFile objects directly.
                # If you wish to enable this functionality, you'll need to implement:
                # 1. A way to save UploadedFile objects to a temporary local path.
                # 2. Call _process_file_with_docling and _store_chunks on those temporary files.
                st.warning("Upload functionality is not fully implemented in the backend `STARDocumentRAG` class yet. Please place documents in `./star_docs` and use 'Reload Documents'.")
                # Example placeholder if you implement it later:
                # num_chunks = st.session_state.rag_system.upload_documents(uploaded_files)
                # if num_chunks > 0:
                #     st.success(f"Successfully processed {num_chunks} document chunks from uploaded files using Docling!")
                # else:
                #     st.warning("No documents were processed from upload.")
            st.rerun() # Changed from experimental_rerun()

        st.divider()

        st.header("Database Info")
        stats = st.session_state.rag_system.get_stats()
        st.metric("Total Document Chunks", stats['total_chunks'])

        if st.button("Clear All Documents from Database"):
            st.session_state.rag_system.clear_database()
            st.session_state.chat_history = []
            st.rerun() # Changed from experimental_rerun()

        st.header("Search Settings")

        num_results = st.slider("Number of results to retrieve", 1, 10, 5)
        st.session_state.num_results = num_results # Store in session state

    st.header("Use this app for basic level run control questions but DOUBLE CHECK with the manual")

    # Get API keys from session state for initialization
    current_api_keys = {
        'openai_api_key': st.session_state.get('openai_api_key'),
        'anthropic_api_key': st.session_state.get('anthropic_api_key'),
        'mistral_api_key': st.session_state.get('mistral_api_key'),
        'google_api_key': st.session_state.get('google_api_key'),
    }

    # Select the correct key based on provider
    provider_key_map = {
        "OpenAI": current_api_keys['openai_api_key'],
        "Anthropic": current_api_keys['anthropic_api_key'],
        "Mistral AI": current_api_keys['mistral_api_key'],
        "Google Gemini": current_api_keys['google_api_key'],
    }
    selected_api_key = provider_key_map.get(st.session_state.llm_provider, "")

    # Set environment variable for OpenAI as fallback
    import os
    if st.session_state.llm_provider == "OpenAI" and selected_api_key:
        os.environ["OPENAI_API_KEY"] = selected_api_key

    llm_client = None
    if selected_api_key:
        llm_client = initialize_llm_client(
            st.session_state.llm_provider,
            selected_api_key,
            st.session_state.selected_model
        )
    else:
        st.warning(f"⚠️ Please enter the API key for {st.session_state.llm_provider} in the sidebar to start chatting.")

    # Check if documents are loaded only if the RAG system is initialized
    if 'rag_system' in st.session_state and st.session_state.rag_system.get_stats()['total_chunks'] == 0:
        st.warning(
            "⚠️ No documents processed yet. "
            "Please place your documentation files (PDF, TXT, MD, DOCX, XLSX, HTML) "
            "into the `./star_docs` directory in your project folder and then click "
            "'Reload Documents from Directory' in the sidebar, or upload them manually."
        )

    user_query = st.chat_input("Ask me about the STAR detector run control system or any alarm response")

    if user_query:
        st.session_state.chat_history.append({"role": "user", "content": user_query})

        if not llm_client:
            st.session_state.chat_history.append({"role": "assistant", "content": "Cannot generate response: LLM client not initialized due to missing API key."})
            st.rerun() # Changed from experimental_rerun()
            return

        with st.spinner("Searching documentation..."):
            # Use num_results from session state
            search_results = st.session_state.rag_system.search_documents(
                user_query,
                n_results=st.session_state.num_results
            )

        if search_results and search_results['documents'] and search_results['documents'][0]:
            context_chunks = []
            for i, doc_content in enumerate(search_results['documents'][0]):
                metadata = search_results['metadatas'][0][i]
                context_chunks.append({
                    'document': doc_content, # 'document' key as per generate_response expectation
                    'metadata': metadata
                })

            with st.spinner("Generating response..."):
                response = generate_response(llm_client, user_query, context_chunks)

            if response:
                st.session_state.chat_history.append({"role": "assistant", "content": response})
        else:
            st.session_state.chat_history.append({
                "role": "assistant",
                "content": "I couldn't find relevant information in the uploaded documents. Please check if the documents contain information related to your query."
            })
        st.rerun() # Changed from experimental_rerun()

    # Display chat history
    # This loop is outside the if user_query block to ensure history is always displayed
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.write(message["content"])

    # Show retrieved documents (expandable) - Ensure search_results is available
    if 'search_results' in locals() and search_results and search_results.get('documents') and search_results['documents'][0]:
        with st.expander("📄 Retrieved Documents", expanded=False):
            for i, doc_content in enumerate(search_results['documents'][0]):
                metadata = search_results['metadatas'][0][i]
                st.write(f"**Source:** {metadata.get('source_file', 'Unknown')}")
                st.write(f"**Subsystem:** {metadata.get('subsystem', 'Unknown')}")
                st.write(f"**Content Preview:** {doc_content[:300]}...")
                st.divider()
    elif 'search_results' in locals() and search_results and not search_results['documents'][0]:
        with st.expander("📄 Retrieved Documents", expanded=False):
            st.write("No documents were retrieved for the last query.")

    st.sidebar.divider() # Add a divider at the end of sidebar

if __name__ == "__main__":
    main()