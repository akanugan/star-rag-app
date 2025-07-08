# Main app for the STAR Detector Documentation Assistant
# This app is used to upload documents to the local RAG database and then use the RAG database to answer questions about the STAR detector documentation.
import streamlit as st
import os
from pathlib import Path
import chromadb
from sentence_transformers import SentenceTransformer
# from langchain.text_splitter import RecursiveCharacterTextSplitter # Keep this as it's still used
from langchain.document_loaders import PyPDFLoader, TextLoader # Keeping these as they might be implicit deps or useful for fallback if docling fails
from langchain.docstore.document import Document # For creating LangChain Document from Docling output
import uuid
from groq import Groq
import time

# --- NEW IMPORTS FOR DOCLING ---
# Assuming 'docling' is installed via pip install docling
from docling.document_converter import DocumentConverter
# -----------------------------

# Page configuration
st.set_page_config(
    page_title="STAR Detector Documentation Assistant",
    page_icon="⭐⭐⭐⭐",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Text splitter (retained from original LangChain setup)
from langchain.text_splitter import RecursiveCharacterTextSplitter


class STARDocumentRAG:
    def __init__(self, db_path="./star_docs_db_chroma", doc_dir="./star_docs"):
        self.client = chromadb.PersistentClient(path=db_path)
        self.collection_name = "star_detector_docs"

        # Create or get collection
        try:
            self.collection = self.client.create_collection(self.collection_name)
        except Exception as e:
            # Handle case where collection might exist but is corrupted or incompatible
            st.warning(f"Could not create collection, attempting to get existing: {e}")
            self.collection = self.client.get_collection(self.collection_name)


        # Initialize embedding model with caching
        if 'embedder' not in st.session_state:
            with st.spinner("Loading embedding model..."):
                st.session_state.embedder = SentenceTransformer('all-MiniLM-L6-v2')

        self.embedder = st.session_state.embedder

        # Text splitter
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            separators=["\n\n", "\n", ".", "!", "?", ",", " ", ""]
        )
        self.doc_dir = Path(doc_dir) # Store the document directory path

        # --- Initialize Docling Converter ---
        self.docling_converter = DocumentConverter()
        # ----------------------------------

        # Automatically load documents on initialization if the collection is empty
        if self.collection.count() == 0:
            st.info(f"No documents found in database. Attempting to load from '{self.doc_dir}'...")
            self.load_documents_from_directory()

    def _process_file_with_docling(self, file_path_str, original_filename):
        """
        Helper to process a single file using Docling and return a list of LangChain Document objects.
        Docling excels at parsing diverse formats and extracting rich structure.
        We'll convert the Docling output to Markdown for consistency with existing chunking.
        """
        try:
            # Use Docling's DocumentConverter
            # Docling can take local paths, URLs, or binary streams
            docling_result = self.docling_converter.convert(file_path_str)

            # Docling returns a DoclingDocument.
            # A common approach for RAG is to export to Markdown, which preserves structure.
            markdown_content = docling_result.document.export_to_markdown()

            # Create a LangChain-like Document object from Docling's output
            # You can extract more metadata from docling_result.document if needed
            lc_document = Document(
                page_content=markdown_content,
                metadata={
                    "source_file": original_filename,
                    "file_type": Path(original_filename).suffix.lower(),
                    "subsystem": self._extract_subsystem(original_filename),
                    # Docling can potentially extract more (e.g., 'title', 'authors')
                    # You might access docling_result.document.metadata or other attributes
                }
            )
            return [lc_document] # Return as a list to be consistent with LangChain loaders

        except Exception as e:
            st.error(f"Error processing {original_filename} with Docling: {e}")
            return []

    def load_documents_from_directory(self):
        """Load documents from a specified directory and add to vector database"""
        if not self.doc_dir.exists():
            st.warning(f"Document directory '{self.doc_dir}' does not exist. Please create it and place your documents inside.")
            return 0

        processed_count = 0
        all_chunks = []

        # Supported file extensions (Docling supports more)
        supported_extensions = ['.pdf', '.txt', '.md', '.docx', '.xlsx', '.html']

        # Iterate through files in the directory
        for file_path in self.doc_dir.iterdir():
            if file_path.is_file() and file_path.suffix.lower() in supported_extensions:
                documents = self._process_file_with_docling(str(file_path), file_path.name)
                if documents:
                    # Docling output is already a LangChain Document (or converted to one)
                    # We can directly split these documents into chunks
                    chunks = self.text_splitter.split_documents(documents)
                    all_chunks.extend(chunks)
                    processed_count += 1

        if all_chunks:
            self._store_chunks(all_chunks)
            st.success(f"Successfully processed {len(all_chunks)} document chunks from {processed_count} files in '{self.doc_dir}' using Docling!")
        elif processed_count > 0:
            st.warning(f"Processed {processed_count} files from '{self.doc_dir}', but no chunks were extracted (possibly due to empty files or very small content).")
        else:
            st.warning(f"No supported documents found in directory '{self.doc_dir}'.")

        return len(all_chunks)


    def upload_documents(self, uploaded_files):
        """Process uploaded files and add to vector database using Docling"""
        all_chunks = []

        for uploaded_file in uploaded_files:
            try:
                # Save uploaded file temporarily
                temp_path = f"temp_{uploaded_file.name}"
                with open(temp_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())

                # --- Use Docling for processing uploaded files ---
                documents = self._process_file_with_docling(temp_path, uploaded_file.name)
                # -------------------------------------------------

                if documents:
                    # Split into chunks
                    chunks = self.text_splitter.split_documents(documents)
                    all_chunks.extend(chunks)

                # Clean up temp file
                os.remove(temp_path)

            except Exception as e:
                st.error(f"Error processing {uploaded_file.name}: {e}")

        if all_chunks:
            self._store_chunks(all_chunks)

        return len(all_chunks)

    def _extract_subsystem(self, filename):
        """Extract STAR subsystem from filename"""
        subsystems = ['tpc', 'emc', 'tof', 'ftpc', 'rich', 'svt', 'ssd', 'pmd', 'bbc', 'trigger']
        filename_lower = filename.lower()

        for subsystem in subsystems:
            if subsystem in filename_lower:
                return subsystem.upper()
        return 'GENERAL'

    def _store_chunks(self, chunks):
        """Store chunks in ChromaDB"""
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

    def search_documents(self, query, n_results=5, subsystem_filter=None):
        """Search for relevant documents"""
        where_filter = {}
        if subsystem_filter and subsystem_filter != "All":
            where_filter['subsystem'] = subsystem_filter

        try:
            results = self.collection.query(
                query_texts=[query],
                n_results=n_results,
                where=where_filter if where_filter else None
            )
            return results
        except Exception as e:
            st.error(f"Search error: {e}")
            return None

    def get_stats(self):
        """Get database statistics"""
        try:
            count = self.collection.count()
            return {'total_chunks': count}
        except:
            return {'total_chunks': 0}

    def clear_database(self):
        """Clears all data from the ChromaDB collection"""
        try:
            # When deleting a collection, it also removes it from the client,
            # so we need to recreate it.
            self.client.delete_collection(name=self.collection_name)
            self.collection = self.client.create_collection(self.collection_name)
            st.success("Database cleared successfully!")
        except Exception as e:
            st.error(f"Error clearing database: {e}")


def initialize_groq_client():
    """Initialize Groq client"""
    # Prioritize environment variable, then session state
    api_key = os.getenv('GROQ_API_KEY')
    if not api_key:
        api_key = st.session_state.get('groq_api_key')

    if api_key:
        return Groq(api_key=api_key)
    return None

def generate_response(client, query, context_chunks):
    """Generate response using Groq API"""
    # Prepare context from retrieved chunks
    context = "\n\n".join([
        f"Source: {chunk['metadata']['source_file']}\n{chunk['document']}"
        for chunk in context_chunks
    ])

    # Create prompt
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
        response = client.chat.completions.create(
            messages=[
                {"role": "system", "content": "You are an expert assistant for the STAR detector documentation."},
                {"role": "user", "content": prompt}
            ],
            #model="llama-3.1-70b-versatile",  # deprecated
            model="llama-3.3-70b-versatile",
            #model="mixtral-8x7b-32768",
            temperature=0.3,
            max_tokens=1024,
        )
        return response.choices[0].message.content
    except Exception as e:
        st.error(f"Error generating response: {e}")
        return None

def main():
    # Initialize session state
    # IMPORTANT: The STARDocumentRAG initialization now attempts to load docs from dir
    if 'rag_system' not in st.session_state:
        st.session_state.rag_system = STARDocumentRAG(
            db_path="./star_docs_db_chroma", # Path for ChromaDB storage
            doc_dir="./star_docs" # Directory where your source docs are
        )

    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []

    # Title and description
    st.title("⭐ STAR Detector Run Control AI Assistant")
    st.markdown("*Your AI assistant for STAR detector documentation using local docling(+RAG) and Groq API*")

    # Sidebar for configuration
    with st.sidebar:
        st.header("🔧 Configuration")

        # Groq API Key
        groq_api_key = st.text_input(
            "Groq API Key",
            type="password",
            value=st.session_state.get('groq_api_key', ''),
            help="Get your free API key from https://console.groq.com/"
        )
        st.session_state.groq_api_key = groq_api_key

        st.divider()

        # Document Management Section
        st.header("📚 Document Management")

        # Button to re-process documents from the directory
        if st.button("Reload Documents from Directory (Clear & Re-ingest)"):
            st.session_state.rag_system.clear_database() # Clear old data first
            st.session_state.rag_system.load_documents_from_directory()
            st.session_state.chat_history = [] # Clear chat history after reload

        st.subheader("Or Upload New Documents (for this session)")
        uploaded_files = st.file_uploader(
            "Upload additional documents (will be added to existing DB)",
            accept_multiple_files=True,
            type=['pdf', 'txt', 'md', 'docx', 'xlsx', 'html'], # Expanded types for Docling
            help="Upload PDF, TXT, MD, DOCX, XLSX, or HTML files"
        )

        if uploaded_files and st.button("Process Uploaded Documents"):
            with st.spinner("Processing uploaded documents..."):
                num_chunks = st.session_state.rag_system.upload_documents(uploaded_files)
                if num_chunks > 0:
                    st.success(f"Successfully processed {num_chunks} document chunks from uploaded files using Docling!")
                else:
                    st.warning("No documents were processed from upload.")

        st.divider()

        # Database Stats
        st.header("📊 Database Info")
        stats = st.session_state.rag_system.get_stats()
        st.metric("Total Document Chunks", stats['total_chunks'])

        # Add a clear database button
        if st.button("Clear All Documents from Database"):
            st.session_state.rag_system.clear_database()
            st.session_state.chat_history = [] # Clear chat history after clearing DB


        # Search Settings
        st.header("🔍 Search Settings")
        subsystem_filter = st.selectbox(
            "Filter by Subsystem",
            ["All", "TPC", "EMC", "TOF", "FTPC", "RICH", "SVT", "SSD", "PMD", "BBC", "TRIGGER", "GENERAL"]
        )

        num_results = st.slider("Number of results to retrieve", 1, 10, 5)

    # Main chat interface
    st.header("💬 Ask about STAR Detector")

    # Check if setup is complete
    if not groq_api_key:
        st.warning("⚠️ Please enter your Groq API key in the sidebar to start chatting.")
        st.info("Get a free API key at [console.groq.com](https://console.groq.com/)")
        return

    # Updated warning for no documents
    if stats['total_chunks'] == 0:
        st.warning(
            "⚠️ No documents processed yet. "
            "Please place your documentation files (PDF, TXT, MD, DOCX, XLSX, HTML) "
            "into the `./star_docs` directory in your project folder and then click "
            "'Reload Documents from Directory' in the sidebar, or upload them manually."
        )
        # We don't return here so the user can still put files in the directory and then reload
        # or try to upload manually.

    # Chat input
    user_query = st.chat_input("Ask me anything about the STAR detector...")

    if user_query:
        # Add user message to chat history
        st.session_state.chat_history.append({"role": "user", "content": user_query})

        # Search for relevant documents
        with st.spinner("Searching documentation..."):
            search_results = st.session_state.rag_system.search_documents(
                user_query,
                n_results=num_results,
                subsystem_filter=subsystem_filter
            )

        if search_results and search_results['documents'][0]:
            # Prepare context chunks
            context_chunks = []
            for i, doc in enumerate(search_results['documents'][0]):
                context_chunks.append({
                    'document': doc,
                    'metadata': search_results['metadatas'][0][i]
                })

            # Generate response
            groq_client = initialize_groq_client()
            if groq_client:
                with st.spinner("Generating response..."):
                    response = generate_response(groq_client, user_query, context_chunks)

                if response:
                    # Add assistant response to chat history
                    st.session_state.chat_history.append({"role": "assistant", "content": response})
        else:
            st.session_state.chat_history.append({
                "role": "assistant",
                "content": "I couldn't find relevant information in the uploaded documents. Please check if the documents contain information related to your query."
            })

    # Display chat history
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.write(message["content"])

    # Show retrieved documents (expandable)
    if user_query and 'search_results' in locals() and search_results and search_results['documents'][0]:
        with st.expander("📄 Retrieved Documents", expanded=False):
            for i, doc in enumerate(search_results['documents'][0]):
                metadata = search_results['metadatas'][0][i]
                st.write(f"**Source:** {metadata.get('source_file', 'Unknown')}")
                st.write(f"**Subsystem:** {metadata.get('subsystem', 'Unknown')}")
                st.write(f"**Content Preview:** {doc[:300]}...")
                st.divider()

if __name__ == "__main__":
    main()