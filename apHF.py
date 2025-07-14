import os
import sys
import gc

# --- Fix for sqlite3 version incompatibility with ChromaDB ---
try:
    __import__('pysqlite3')
    sys.modules['sqlite3'] = sys.modules.pop('pysqlite3')
except ImportError:
    pass

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
gc.collect()

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.docstore.document import Document
from docling.document_converter import DocumentConverter
from pathlib import Path
import uuid
import gradio as gr

# LLM providers
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_mistralai import ChatMistralAI

class STARDocumentRAG:
    def __init__(self):
        self.db_path = "/tmp/chroma_db"
        self.client = chromadb.PersistentClient(
            path=self.db_path,
            settings=Settings(
                anonymized_telemetry=False,
                allow_reset=True,
                is_persistent=True
            )
        )
        self.collection_name = "star_detector_docs"
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        if not hasattr(self, 'embedder'):
            self.embedder = SentenceTransformer('all-MiniLM-L6-v2')
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            separators=["\n\n", "\n", ".", "!", "?", ",", " ", ""]
        )
        self.docling_converter = DocumentConverter()
        if self.collection.count() == 0:
            self.load_documents()

    def load_documents(self):
        doc_dir = Path(".")
        processed_count = 0
        all_chunks = []
        supported_extensions = ['.pdf', '.txt', '.md', '.docx', '.xlsx', '.html']
        files = [f for f in doc_dir.iterdir() if f.is_file() and f.suffix.lower() in supported_extensions]
        if not files:
            return "No supported documents found in the main directory."
        for file_path in files:
            try:
                docling_result = self.docling_converter.convert(str(file_path))
                if docling_result and hasattr(docling_result, 'document') and docling_result.document:
                    markdown_content = docling_result.document.export_to_markdown()
                    lc_document = Document(
                        page_content=markdown_content,
                        metadata={
                            "source_file": file_path.name,
                            "file_type": file_path.suffix.lower(),
                            "subsystem": self._extract_subsystem(file_path.name),
                        }
                    )
                    chunks = self.text_splitter.split_documents([lc_document])
                    all_chunks.extend(chunks)
                    processed_count += 1
            except Exception as e:
                pass
        if all_chunks:
            self._store_chunks(all_chunks)
            return f"Processed {len(all_chunks)} chunks from {processed_count} files."
        else:
            return "No chunks extracted from documents."

    def _store_chunks(self, chunks):
        texts = [chunk.page_content for chunk in chunks]
        metadatas = [chunk.metadata for chunk in chunks]
        ids = [str(uuid.uuid4()) for _ in chunks]
        embeddings = self.embedder.encode(texts).tolist()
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
                n_results=n_results,
                include=["documents", "metadatas"]
            )
            return results
        except Exception as e:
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
            return "Database cleared successfully."
        except Exception as e:
            return f"Error clearing database: {e}"

    def _extract_subsystem(self, filename: str) -> str:
        parts = filename.split('_')
        if len(parts) > 1:
            return parts[0].upper()
        return "UNKNOWN"

# Instantiate RAG system (singleton for Gradio session)
rag = STARDocumentRAG()

# LLM provider/model options
PROVIDERS = ["Groq", "OpenAI", "Anthropic", "Mistral AI"]
PROVIDER_MODELS = {
    "Groq": ["mixtral-8x7b-32768", "llama3-8b-8192", "llama3-70b-8192"],
    "OpenAI": ["gpt-3.5-turbo", "gpt-4o-mini", "gpt-4o", "gpt-4-turbo"],
    "Anthropic": ["claude-3-haiku-20240307", "claude-3-sonnet-20240229", "claude-3-opus-20240229"],
    "Mistral AI": ["mistral-7b-instruct", "mistral-small-latest", "mistral-large-latest"]
}

# LLM client initialization

def initialize_llm_client(provider_name: str, api_key: str, model_name: str):
    temperature = 0.3
    if provider_name == "Groq":
        if api_key:
            return ChatGroq(groq_api_key=api_key, model_name=model_name, temperature=temperature)
        else:
            return None
    elif provider_name == "OpenAI":
        if api_key:
            return ChatOpenAI(openai_api_key=api_key, model_name=model_name, temperature=temperature)
        else:
            return None
    elif provider_name == "Anthropic":
        if api_key:
            return ChatAnthropic(anthropic_api_key=api_key, model_name=model_name, temperature=temperature)
        else:
            return None
    elif provider_name == "Mistral AI":
        if api_key:
            return ChatMistralAI(mistral_api_key=api_key, model_name=model_name, temperature=temperature)
        else:
            return None
    else:
        return None

def generate_response(llm_client, query: str, context_chunks: list):
    context = "\n\n".join([
        f"Source: {meta.get('source_file', 'Unknown')}\n{doc}" for doc, meta in zip(context_chunks["documents"][0], context_chunks["metadatas"][0])
    ])
    prompt = f"""You are an expert assistant for the STAR detector at RHIC. Use the provided documentation context to answer questions accurately and comprehensively.\n\nContext from STAR documentation:\n{context}\n\nQuestion: {query}\n\nInstructions:\n- Answer based primarily on the provided context\n- If the context doesn't contain enough information, say so clearly\n- Include relevant technical details and specifications\n- Mention source documents when referencing specific information\n- Use proper physics and detector terminology\n\nAnswer:"""
    try:
        response_obj = llm_client.invoke(input=prompt)
        return response_obj.content
    except Exception as e:
        return f"Error generating response: {e}"

def gradio_search(query, n_results, provider, model, api_key):
    if not query:
        return "Please enter a query.", None, None, None
    results = rag.search_documents(query, n_results)
    if results and results["documents"]:
        display = []
        for i, (doc, metadata) in enumerate(zip(results["documents"][0], results["metadatas"][0])):
            display.append(f"**Result {i+1}**\n**Source:** {metadata.get('source_file', 'Unknown')}\n**Subsystem:** {metadata.get('subsystem', 'Unknown')}\n\n{doc[:500]}{'...' if len(doc) > 500 else ''}")
        full_context = "\n\n---\n\n".join(results["documents"][0])
        # LLM call
        llm_client = initialize_llm_client(provider, api_key, model)
        if llm_client:
            answer = generate_response(llm_client, query, results)
        else:
            answer = "No valid API key provided or LLM client could not be initialized."
        return "\n\n".join(display), full_context, answer, None
    else:
        return "No relevant documents found.", None, None, None

def gradio_reload():
    msg = rag.load_documents()
    return msg

def gradio_clear():
    msg = rag.clear_database()
    return msg

def gradio_stats():
    stats = rag.get_stats()
    return f"Total documents: {stats['total_documents']}\nCollection: {stats['collection_name']}"

def update_models(provider):
    return gr.Dropdown.update(choices=PROVIDER_MODELS[provider], value=PROVIDER_MODELS[provider][0])

with gr.Blocks() as demo:
    gr.Markdown("# ⭐ STAR Detector RAG System (Gradio)")
    gr.Markdown("AI-powered document search and question answering for STAR Detector documentation.")

    with gr.Accordion("ℹ️ How to use this app", open=False):
        gr.Markdown("""
        ## What This App Does
        - **Semantic Search:** Enter a question or keywords, and the app finds the most relevant chunks from your STAR detector documentation (PDF, DOCX, TXT, etc.).
        - **LLM-Powered Answers:** The app can send your question and the retrieved context to a large language model (LLM) of your choice (OpenAI, Groq, Anthropic, Mistral) and display a synthesized answer.
        - **Provider Flexibility:** Choose from multiple LLM providers and models.
        - **Document Management:** Reload or clear the document database at any time.

        ## How to Use

        1. **Get your API key** from your chosen provider:
            - [OpenAI](https://platform.openai.com/account/api-keys)
            - [Groq](https://console.groq.com/)
            - [Anthropic](https://console.anthropic.com/settings/keys)
            - [Mistral](https://console.mistral.ai/api-keys/)
        2. **Enter your question** in the input box.
        3. **Select provider/model** and paste your API key.
        4. **Click Search** to get document results and an LLM-powered answer.
        5. **Use Reload/Clear** to manage the document database.

        ## What the App Can and Can't Do

        | Feature                        | Supported? | Notes                                                                 |
        |---------------------------------|:----------:|-----------------------------------------------------------------------|
        | Search your uploaded documents  |    ✅      | Finds and displays relevant text chunks                               |
        | Query LLMs for answers         |    ✅      | Uses your API key for OpenAI, Groq, Anthropic, or Mistral             |
        | Supports multiple file types    |    ✅      | PDF, DOCX, TXT, MD, XLSX, HTML                                       |
        | Shows images from documents     |    ❌      | Only text is extracted and shown                                      |
        | Private document storage        |    ❌      | All files are visible in public Spaces (use Private Space for privacy)|
        | Edit or annotate docs in app    |    ❌      | Not supported                                                         |
        | Upload new docs via web UI      |    ❌      | Add new files via repo or Space file upload, then reload in the app   |

        ## Security & Privacy

        - **API Keys:** Your API key is only used in your session and is not stored by the app.
        - **Document Privacy:** In public Hugging Face Spaces, all uploaded files are visible to anyone. Use a Private Space for confidential documents.

        ## Troubleshooting

        - **LLM Answer is empty or error:** Check your API key and model selection.
        - **No results found:** Try different keywords or check that your documents are properly loaded.
        - **App is slow on first run:** The app processes and embeds all documents on first use, which can take time.
        """)

    with gr.Row():
        query = gr.Textbox(label="Enter your question or search terms", placeholder="e.g., How do I configure the detector?")
        n_results = gr.Slider(1, 10, value=5, step=1, label="Number of results")

    with gr.Row():
        provider = gr.Dropdown(choices=PROVIDERS, value=PROVIDERS[0], label="LLM Provider")
        model = gr.Dropdown(choices=PROVIDER_MODELS[PROVIDERS[0]], value=PROVIDER_MODELS[PROVIDERS[0]][0], label="Model")
        api_key = gr.Textbox(label="API Key", type="password")

    search_btn = gr.Button("Search")
    results_box = gr.Markdown()
    context_box = gr.Textbox(label="Full Context for AI Analysis", lines=8)
    answer_box = gr.Textbox(label="LLM Answer", lines=8)

    with gr.Row():
        reload_btn = gr.Button("Reload Documents")
        clear_btn = gr.Button("Clear Database")
        stats_btn = gr.Button("Show Stats")

    status_box = gr.Textbox(label="Status", lines=2)

    provider.change(fn=update_models, inputs=provider, outputs=model)
    search_btn.click(fn=gradio_search, inputs=[query, n_results, provider, model, api_key], outputs=[results_box, context_box, answer_box, status_box])
    reload_btn.click(fn=gradio_reload, inputs=None, outputs=status_box)
    clear_btn.click(fn=gradio_clear, inputs=None, outputs=status_box)
    stats_btn.click(fn=gradio_stats, inputs=None, outputs=status_box)

demo.launch()