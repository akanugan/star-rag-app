import streamlit as st
import os
import sys
import gc

# --- Fix for sqlite3 version incompatibility with ChromaDB ---
try:
    __import__('pysqlite3')
    sys.modules['sqlite3'] = sys.modules.pop('pysqlite3')
except ImportError:
    pass

# Set environment variables for better compatibility
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

# Force garbage collection
gc.collect()

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.docstore.document import Document
from docling.document_converter import DocumentConverter
from pathlib import Path
import uuid

# Page configuration
st.set_page_config(
    page_title="STAR Detector RAG System",
    page_icon="⭐⭐⭐⭐",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state
if 'initialized' not in st.session_state:
    st.session_state.initialized = False
if 'rag_system' not in st.session_state:
    st.session_state.rag_system = None

class STARDocumentRAG:
    def __init__(self):
        # Use /tmp for deployment
        self.db_path = "/tmp/chroma_db"

        # Initialize ChromaDB
        self.client = chromadb.PersistentClient(
            path=self.db_path,
            settings=Settings(
                anonymized_telemetry=False,
                allow_reset=True,
                is_persistent=True
            )
        )

        self.collection_name = "star_detector_docs"

        # Create or get collection
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}
        )

        # Initialize embedding model
        if 'embedder' not in st.session_state:
            with st.spinner("Loading embedding model..."):
                st.session_state.embedder = SentenceTransformer('all-MiniLM-L6-v2')

        self.embedder = st.session_state.embedder

        # Initialize text splitter
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            separators=["\n\n", "\n", ".", "!", "?", ",", " ", ""]
        )

        # Initialize Docling
        self.docling_converter = DocumentConverter()

        # Load documents if collection is empty
        if self.collection.count() == 0:
            self.load_documents()

    def load_documents(self):
        doc_dir = Path("star_docs")
        if not doc_dir.exists():
            st.warning("Document directory 'star_docs' not found.")
            return

        processed_count = 0
        all_chunks = []

        supported_extensions = ['.pdf', '.txt', '.md', '.docx', '.xlsx', '.html']
        files = [f for f in doc_dir.iterdir() if f.is_file() and f.suffix.lower() in supported_extensions]

        if not files:
            st.warning("No supported documents found in 'star_docs' directory.")
            return

        progress_bar = st.progress(0)
        status_text = st.empty()

        for i, file_path in enumerate(files):
            status_text.text(f"Processing {file_path.name}...")

            try:
                # Process with Docling
                docling_result = self.docling_converter.convert(str(file_path))

                if docling_result and hasattr(docling_result, 'document') and docling_result.document:
                    markdown_content = docling_result.document.export_to_markdown()

                    # Create LangChain document
                    lc_document = Document(
                        page_content=markdown_content,
                        metadata={
                            "source_file": file_path.name,
                            "file_type": file_path.suffix.lower(),
                            "subsystem": self._extract_subsystem(file_path.name),
                        }
                    )

                    # Split into chunks
                    chunks = self.text_splitter.split_documents([lc_document])
                    all_chunks.extend(chunks)
                    processed_count += 1

            except Exception as e:
                st.error(f"Error processing {file_path.name}: {e}")

            progress_bar.progress((i + 1) / len(files))

        progress_bar.empty()
        status_text.empty()

        if all_chunks:
            self._store_chunks(all_chunks)
            st.success(f"✅ Processed {len(all_chunks)} chunks from {processed_count} files")
        else:
            st.warning("No chunks extracted from documents")

    def _store_chunks(self, chunks):
        texts = [chunk.page_content for chunk in chunks]
        metadatas = [chunk.metadata for chunk in chunks]
        ids = [str(uuid.uuid4()) for _ in chunks]

        # Generate embeddings
        embeddings = self.embedder.encode(texts).tolist()

        # Store in batches
        batch_size = 100
        for i in range(0, len(texts), batch_size):
            end_idx = min(i + batch_size, len(texts))
            self.collection.add(
                documents=texts[i:end_idx],
                embeddings=embeddings[i:end_idx],
                metadatas=metadatas[i:end_idx],
                ids=ids[i:end_idx]
            )

    def search_documents(self, query: str, n_results: int = 5):
        try:
            results = self.collection.query(
                query_texts=[query],
                n_results=n_results
            )
            return results
        except Exception as e:
            st.error(f"Search error: {e}")
            return None

    def get_stats(self):
        return {
            "total_documents": self.collection.count(),
            "collection_name": self.collection_name
        }

    def clear_database(self):
        try:
            self.client.delete_collection(self.collection_name)
            self.collection = self.client.create_collection(self.collection_name)
            st.success("Database cleared successfully")
        except Exception as e:
            st.error(f"Error clearing database: {e}")

    def _extract_subsystem(self, filename: str) -> str:
        parts = filename.split('_')
        if len(parts) > 1:
            return parts[0].upper()
        return "UNKNOWN"

def initialize_rag_system():
    """Initialize the RAG system with error handling"""
    try:
        with st.spinner("Initializing RAG system..."):
            rag = STARDocumentRAG()
            st.session_state.rag_system = rag
            st.session_state.initialized = True
            return True
    except Exception as e:
        st.error(f"Failed to initialize RAG system: {e}")
        return False

def main():
    st.title("STAR Detector RAG System")
    st.write("AI-powered document search and question answering for STAR Detector documentation")

    # Initialize RAG system if not already done
    if not st.session_state.initialized:
        if not initialize_rag_system():
            st.stop()

    rag = st.session_state.rag_system

    # Sidebar
    with st.sidebar:
        st.header("Controls")

        # Database stats
        stats = rag.get_stats()
        st.write("**Database Stats:**")
        st.write(f"- Total documents: {stats['total_documents']}")
        st.write(f"- Collection: {stats['collection_name']}")

        # Database controls
        if st.button("🔄 Reload Documents"):
            st.session_state.initialized = False
            st.rerun()

        if st.button("🗑️ Clear Database"):
            rag.clear_database()
            st.rerun()

        st.divider()

        # Search settings
        st.write("**Search Settings:**")
        n_results = st.slider("Number of results", 1, 10, 5)

    # Main content
    st.header("Document Search")

    # Search interface
    query = st.text_input("Enter your question or search terms:", placeholder="e.g., How do I configure the detector?")

    if query:
        with st.spinner("Searching documents..."):
            results = rag.search_documents(query, n_results)

            if results and results["documents"]:
                st.subheader(f"📄 Found {len(results['documents'][0])} relevant documents:")

                # Display results
                for i, (doc, metadata) in enumerate(zip(results["documents"][0], results["metadatas"][0])):
                    with st.expander(f"📋 Result {i+1} - {metadata.get('source_file', 'Unknown')}"):
                        st.write("**Source:**", metadata.get('source_file', 'Unknown'))
                        st.write("**Subsystem:**", metadata.get('subsystem', 'Unknown'))
                        st.write("**Content:**")
                        st.text(doc[:500] + "..." if len(doc) > 500 else doc)

                # Show full context for LLM
                st.subheader("🔍 Full Context for AI Analysis")
                full_context = "\n\n---\n\n".join(results["documents"][0])
                st.text_area("Context:", full_context, height=300)

            else:
                st.warning("No relevant documents found. Try different search terms.")

    # Instructions
    with st.expander("ℹ️ How to use this system"):
        st.write("""
        1. **Search**: Enter questions or keywords to search through STAR Detector documentation
        2. **Review Results**: Click on results to see detailed document content
        3. **Use Context**: Copy the full context to use with external AI tools
        4. **Reload**: Use the sidebar to reload documents or clear the database

        **Supported file types**: PDF, TXT, MD, DOCX, XLSX, HTML
        """)

if __name__ == "__main__":
    main()