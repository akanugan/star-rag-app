import warnings
warnings.filterwarnings("ignore", message="'pin_memory' argument is set as true but not supported on MPS now, then device pinned memory won't be used.")

# Optimize sqlite3 import - only do once
try:
    import pysqlite3
    import sys
    sys.modules["sqlite3"] = pysqlite3
except ImportError:
    pass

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
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache
from typing import List, Dict, Optional
import gc
from docling.document_converter import DocumentConverter
from langchain_google_genai import ChatGoogleGenerativeAI

# Configure page once
st.set_page_config(
    page_title="STAR Detector Run Control AI Assistant",
    page_icon="⭐⭐⭐⭐",
    layout="wide",
    initial_sidebar_state="expanded"
)

class STARDocumentRAG:
    def __init__(self, db_path: str, doc_dir: str):
        self.client = chromadb.PersistentClient(path=db_path)
        self.collection_name = "star_detector_docs"
        
        # Initialize collection
        try:
            self.collection = self.client.create_collection(self.collection_name)
        except Exception:
            self.collection = self.client.get_collection(self.collection_name)
        
        # Initialize embedding model with caching
        if 'embedder' not in st.session_state:
            with st.spinner("Loading embedding model..."):
                st.session_state.embedder = SentenceTransformer('all-MiniLM-L6-v2', device='cpu')
        self.embedder = st.session_state.embedder
        
        # Optimize text splitter settings for better performance
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,  # Reduced for faster processing
            chunk_overlap=100,  # Reduced overlap
            separators=["\n\n", "\n", ".", "!", "?"]  # Fewer separators
        )
        self.doc_dir = Path(doc_dir)
        
        # Cache DocumentConverter in session state for reuse
        if 'docling_converter' not in st.session_state:
            st.session_state.docling_converter = DocumentConverter()
        self.docling_converter = st.session_state.docling_converter
        
        # Load documents if collection is empty
        if self.collection.count() == 0:
            st.info(f"No documents found in database. Loading from '{self.doc_dir}'...")
            self.load_documents_from_directory()

    def _process_file_with_docling(self, file_path_str: str, original_filename: str) -> List[Document]:
        """Process a single file with error handling and optimization"""
        try:
            docling_result = self.docling_converter.convert(file_path_str)
            if not docling_result or not hasattr(docling_result, 'document') or not docling_result.document:
                return []
                
            markdown_content = docling_result.document.export_to_markdown()
            if not markdown_content.strip():  # Skip empty content
                return []
                
            lc_document = Document(
                page_content=markdown_content,
                metadata={
                    "source_file": original_filename,
                    "file_type": Path(original_filename).suffix.lower(),
                    "subsystem": self._extract_subsystem(original_filename),
                }
            )
            return [lc_document]
        except Exception as e:
            st.error(f"Error processing {original_filename}: {e}")
            return []

    def load_documents_from_directory(self) -> int:
        """Load documents with parallel processing and optimized batching"""
        if not self.doc_dir.exists():
            st.warning(f"Document directory '{self.doc_dir}' does not exist.")
            return 0
            
        supported_extensions = {'.pdf', '.txt', '.md', '.docx', '.xlsx', '.html'}
        found_files = [f for f in self.doc_dir.iterdir() 
                      if f.is_file() and f.suffix.lower() in supported_extensions]
        
        if not found_files:
            st.warning(f"No supported documents found in directory '{self.doc_dir}'.")
            return 0

        all_chunks = []
        processed_count = 0
        
        # Process files in parallel for better performance
        with ThreadPoolExecutor(max_workers=3) as executor:  # Limit workers to avoid memory issues
            future_to_file = {
                executor.submit(self._process_file_with_docling, str(file_path), file_path.name): file_path 
                for file_path in found_files
            }
            
            for future in as_completed(future_to_file):
                file_path = future_to_file[future]
                try:
                    documents = future.result()
                    if documents:
                        chunks = self.text_splitter.split_documents(documents)
                        all_chunks.extend(chunks)
                        processed_count += 1
                except Exception as e:
                    st.error(f"Error processing {file_path.name}: {e}")

        if all_chunks:
            self._store_chunks_optimized(all_chunks)
            st.success(f"Successfully processed {len(all_chunks)} chunks from {processed_count} files!")
        elif processed_count > 0:
            st.warning(f"Processed {processed_count} files but no chunks extracted.")
            
        return len(all_chunks)

    def _store_chunks_optimized(self, chunks: List[Document]) -> None:
        """Optimized chunk storage with better memory management"""
        if not chunks:
            return
            
        # Process in smaller batches to avoid memory issues
        batch_size = 50  # Reduced batch size
        embedding_batch_size = 20  # Even smaller for embeddings
        
        for i in range(0, len(chunks), batch_size):
            batch_chunks = chunks[i:i + batch_size]
            texts = [chunk.page_content for chunk in batch_chunks]
            metadatas = [chunk.metadata for chunk in batch_chunks]
            ids = [str(uuid.uuid4()) for _ in batch_chunks]
            
            # Process embeddings in sub-batches
            all_embeddings = []
            for j in range(0, len(texts), embedding_batch_size):
                sub_texts = texts[j:j + embedding_batch_size]
                sub_embeddings = self.embedder.encode(sub_texts, show_progress_bar=False).tolist()
                all_embeddings.extend(sub_embeddings)
                
                # Force garbage collection to free memory
                if j % (embedding_batch_size * 2) == 0:
                    gc.collect()
            
            # Store the batch
            try:
                self.collection.add(
                    documents=texts,
                    embeddings=all_embeddings,
                    metadatas=metadatas,
                    ids=ids
                )
            except Exception as e:
                st.error(f"Error storing batch {i//batch_size + 1}: {e}")
                
            # Progress indicator for large datasets
            if len(chunks) > 100:
                progress = min(100, int((i + batch_size) / len(chunks) * 100))
                st.progress(progress)

    def search_documents(self, query: str, n_results: int = 5) -> Optional[Dict]:
        """Optimized document search with error handling"""
        try:
            results = self.collection.query(
                query_texts=[query],
                n_results=n_results,
                include=['documents', 'metadatas']
            )
            return results
        except Exception as e:
            st.error(f"Search error: {e}")
            return None

    def get_stats(self) -> Dict[str, int]:
        """Get database statistics with error handling"""
        try:
            count = self.collection.count()
            return {'total_chunks': count}
        except Exception:
            return {'total_chunks': 0}

    def clear_database(self) -> None:
        """Clear database with improved error handling"""
        try:
            self.client.delete_collection(name=self.collection_name)
            self.collection = self.client.create_collection(self.collection_name)
            st.success("Database cleared successfully!")
            # Clear any cached data
            gc.collect()
        except Exception as e:
            st.error(f"Error clearing database: {e}")

    @lru_cache(maxsize=100)  # Cache subsystem extraction
    def _extract_subsystem(self, filename: str) -> str:
        """Extract subsystem from filename with caching"""
        filename_lower = filename.lower()
        subsystem_map = {
            "bemc": "BEMC",
            "tpc": "TPC", 
            "tof": "TOF",
            "trigger": "TRIGGER",
            "daq": "TRIGGER"
        }
        
        for key, value in subsystem_map.items():
            if key in filename_lower:
                return value
        return "GENERAL"

@lru_cache(maxsize=10)  # Cache LLM clients
def get_llm_client(model_name: str, temperature: float, api_key: str) -> ChatGoogleGenerativeAI:
    """Get cached LLM client"""
    os.environ["GOOGLE_API_KEY"] = api_key
    return ChatGoogleGenerativeAI(model=model_name, temperature=temperature)

def generate_response_optimized(llm_client, query: str, context_chunks: List[Dict]) -> Optional[str]:
    """Optimized response generation with better context handling"""
    if not context_chunks:
        return "No relevant context found."
    
    # Optimize context building - use list comprehension and join
    context_parts = [
        f"Source: {chunk['metadata']['source_file']}\n{chunk['document'][:500]}..."  # Limit context length
        for chunk in context_chunks[:3]  # Limit number of chunks for speed
    ]
    context = "\n\n".join(context_parts)
    
    # Shorter, more focused prompt for faster processing
    prompt = f"""Based on STAR detector documentation, answer this question concisely:

Context: {context}

Question: {query}

Answer (be specific and reference sources):"""
    
    try:
        response_obj = llm_client.invoke(input=prompt)
        return response_obj.content
    except Exception as e:
        st.error(f"Error generating response: {e}")
        return None

@st.cache_data
def get_model_options():
    """Cache model options"""
    return ["gemini-2.0-flash", "gemini-2.5-pro-preview-03-25", "gemini-2.5-flash-preview-04-17"]

def main():
    # Initialize RAG system with caching
    if 'rag_system' not in st.session_state:
        with st.spinner("Initializing system..."):
            st.session_state.rag_system = STARDocumentRAG(
                db_path="./star_docs_db_chroma",
                doc_dir="./star_docs"
            )
    
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []

    st.title("⭐ STAR Detector Run Control AI Assistant")
    st.markdown("*Ask about the STAR detector run control system or any alarm response*")

    # Sidebar configuration
    with st.sidebar:
        st.header("🔧 Configuration")
        
        # Model selection with caching
        available_models = get_model_options()
        selected_model = st.selectbox(
            "Select Model",
            options=available_models,
            index=0
        )
        st.session_state.selected_model = selected_model

        # API key input
        st.markdown('[Get API key](https://makersuite.google.com/app/apikey)', unsafe_allow_html=True)
        api_key = st.text_input("Google Gemini API Key", type="password")
        st.session_state.google_api_key = api_key

        # Validate API key only when provided
        if api_key:
            try:
                test_client = get_llm_client("gemini-2.0-flash", 0.3, api_key)
                test_client.invoke(input="Hello")
                st.success("✅ API key valid")
            except Exception as e:
                st.error(f"❌ Invalid API key: {e}")

        # Temperature slider
        temperature = st.slider("Temperature", 0.0, 1.0, 0.3, 0.05)
        st.session_state.temperature = temperature

        st.divider()
        
        # Document management
        st.header("Document Management")
        if st.button("🔄 Reload Documents"):
            st.session_state.rag_system.clear_database()
            st.session_state.rag_system.load_documents_from_directory()
            st.session_state.chat_history = []
            st.rerun()

        # Database info
        st.divider()
        st.header("Database Info")
        stats = st.session_state.rag_system.get_stats()
        st.metric("Total Chunks", stats['total_chunks'])
        
        if st.button("🗑️ Clear Database"):
            st.session_state.rag_system.clear_database()
            st.session_state.chat_history = []
            st.rerun()

        # Search settings
        st.header("Search Settings")
        num_results = st.slider("Results to retrieve", 1, 10, 5)
        st.session_state.num_results = num_results

    # Main chat interface
    st.header("💬 Chat Interface")
    
    # Check if ready to chat
    if not api_key:
        st.warning("⚠️ Please enter your Google Gemini API key in the sidebar.")
        return
        
    if st.session_state.rag_system.get_stats()['total_chunks'] == 0:
        st.warning("⚠️ No documents loaded. Please add documents to `./star_docs` and reload.")
        return

    # Chat input
    user_query = st.chat_input("Ask about STAR detector run control...")
    
    if user_query:
        st.session_state.chat_history.append({"role": "user", "content": user_query})
        
        # Get LLM client
        llm_client = get_llm_client(selected_model, temperature, api_key)
        
        # Search and generate response
        with st.spinner("🔍 Searching..."):
            search_results = st.session_state.rag_system.search_documents(
                user_query, st.session_state.num_results
            )
        
        if search_results and search_results['documents'] and search_results['documents'][0]:
            context_chunks = [
                {'document': doc, 'metadata': meta}
                for doc, meta in zip(search_results['documents'][0], search_results['metadatas'][0])
            ]
            
            with st.spinner("🤖 Generating response..."):
                response = generate_response_optimized(llm_client, user_query, context_chunks)
            
            if response:
                st.session_state.chat_history.append({"role": "assistant", "content": response})
        else:
            st.session_state.chat_history.append({
                "role": "assistant", 
                "content": "No relevant information found in the documents."
            })
        
        st.rerun()

    # Display chat history
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.write(message["content"])

    # Show retrieved documents if available
    if 'search_results' in locals() and search_results and search_results.get('documents'):
        with st.expander("📄 Retrieved Documents", expanded=False):
            for i, (doc, metadata) in enumerate(zip(
                search_results['documents'][0], 
                search_results['metadatas'][0]
            )):
                st.write(f"**Source:** {metadata.get('source_file', 'Unknown')}")
                st.write(f"**Subsystem:** {metadata.get('subsystem', 'Unknown')}")
                st.write(f"**Preview:** {doc[:200]}...")
                if i < len(search_results['documents'][0]) - 1:
                    st.divider()

if __name__ == "__main__":
    main() 