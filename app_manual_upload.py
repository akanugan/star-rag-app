import streamlit as st
import os
from pathlib import Path
import chromadb
from sentence_transformers import SentenceTransformer
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.document_loaders import PyPDFLoader, TextLoader
import uuid
from groq import Groq
import time

# Page configuration
st.set_page_config(
    page_title="STAR Detector Documentation Assistant",
    page_icon="⭐",
    layout="wide",
    initial_sidebar_state="expanded"
)

class STARDocumentRAG:
    def __init__(self, db_path="./star_docs_db"):
        self.client = chromadb.PersistentClient(path=db_path)
        self.collection_name = "star_detector_docs"

        # Create or get collection
        try:
            self.collection = self.client.create_collection(self.collection_name)
        except:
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

    def upload_documents(self, uploaded_files):
        """Process uploaded files and add to vector database"""
        all_chunks = []

        for uploaded_file in uploaded_files:
            try:
                # Save uploaded file temporarily
                temp_path = f"temp_{uploaded_file.name}"
                with open(temp_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())

                # Load document based on file type
                if uploaded_file.name.endswith('.pdf'):
                    loader = PyPDFLoader(temp_path)
                elif uploaded_file.name.endswith(('.txt', '.md')):
                    loader = TextLoader(temp_path)
                else:
                    st.warning(f"Unsupported file type: {uploaded_file.name}")
                    continue

                documents = loader.load()

                # Add metadata
                for doc in documents:
                    doc.metadata['source_file'] = uploaded_file.name
                    doc.metadata['file_type'] = uploaded_file.name.split('.')[-1]
                    doc.metadata['subsystem'] = self._extract_subsystem(uploaded_file.name)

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

def initialize_groq_client():
    """Initialize Groq client"""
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
    if 'rag_system' not in st.session_state:
        st.session_state.rag_system = STARDocumentRAG()

    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []

    # Title and description
    st.title("⭐ STAR Detector Documentation Assistant")
    st.markdown("*Your AI assistant for STAR detector documentation using local RAG + Groq API*")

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

        # Document Upload Section
        st.header("📚 Document Management")

        uploaded_files = st.file_uploader(
            "Upload STAR Documentation",
            accept_multiple_files=True,
            type=['pdf', 'txt', 'md'],
            help="Upload PDF, TXT, or Markdown files"
        )

        if uploaded_files and st.button("Process Documents"):
            with st.spinner("Processing documents..."):
                num_chunks = st.session_state.rag_system.upload_documents(uploaded_files)
                if num_chunks > 0:
                    st.success(f"Successfully processed {num_chunks} document chunks!")
                else:
                    st.warning("No documents were processed.")

        st.divider()

        # Database Stats
        st.header("📊 Database Info")
        stats = st.session_state.rag_system.get_stats()
        st.metric("Total Document Chunks", stats['total_chunks'])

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

    if stats['total_chunks'] == 0:
        st.warning("⚠️ Please upload some documentation first using the sidebar.")
        return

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
    if user_query and 'search_results' in locals() and search_results:
        with st.expander("📄 Retrieved Documents", expanded=False):
            for i, doc in enumerate(search_results['documents'][0]):
                metadata = search_results['metadatas'][0][i]
                st.write(f"**Source:** {metadata.get('source_file', 'Unknown')}")
                st.write(f"**Subsystem:** {metadata.get('subsystem', 'Unknown')}")
                st.write(f"**Content Preview:** {doc[:300]}...")
                st.divider()

if __name__ == "__main__":
    main()