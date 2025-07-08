import streamlit as st
import os
import sys

# --- Fix for sqlite3 version incompatibility with ChromaDB ---
try:
    __import__('pysqlite3')
    sys.modules['sqlite3'] = sys.modules.pop('pysqlite3')
except ImportError:
    pass

# Set environment variables for better compatibility
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

# Page configuration
st.set_page_config(
    page_title="STAR Detector RAG",
    page_icon="⭐",
    layout="wide"
)

def main():
    st.title("STAR Detector RAG System")
    st.write("Welcome to the STAR Detector RAG system!")

    # Simple test to see if basic functionality works
    if st.button("Test Basic Functionality"):
        st.success("Basic Streamlit functionality is working!")

        # Test if we can import basic packages
        try:
            import numpy as np
            st.write("✅ NumPy imported successfully")
        except Exception as e:
            st.error(f"❌ NumPy import failed: {e}")

        try:
            import pandas as pd
            st.write("✅ Pandas imported successfully")
        except Exception as e:
            st.error(f"❌ Pandas import failed: {e}")

    # Test ChromaDB import
    if st.button("Test ChromaDB"):
        try:
            import chromadb
            st.write("✅ ChromaDB imported successfully")

            # Try to create a simple client
            client = chromadb.Client()
            st.write("✅ ChromaDB client created successfully")

        except Exception as e:
            st.error(f"❌ ChromaDB test failed: {e}")

    # Test Sentence Transformers
    if st.button("Test Sentence Transformers"):
        try:
            from sentence_transformers import SentenceTransformer
            st.write("✅ SentenceTransformers imported successfully")

            # Try to load a small model
            model = SentenceTransformer('all-MiniLM-L6-v2')
            st.write("✅ Model loaded successfully")

            # Test embedding
            test_text = "Hello world"
            embedding = model.encode(test_text)
            st.write(f"✅ Embedding created: {len(embedding)} dimensions")

        except Exception as e:
            st.error(f"❌ SentenceTransformers test failed: {e}")

    # Test LangChain
    if st.button("Test LangChain"):
        try:
            from langchain.text_splitter import RecursiveCharacterTextSplitter
            st.write("✅ LangChain imported successfully")

            # Test text splitter
            splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
            st.write("✅ Text splitter created successfully")

        except Exception as e:
            st.error(f"❌ LangChain test failed: {e}")

    # Test Docling
    if st.button("Test Docling"):
        try:
            from docling.document_converter import DocumentConverter
            st.write("✅ Docling imported successfully")

            converter = DocumentConverter()
            st.write("✅ DocumentConverter created successfully")

        except Exception as e:
            st.error(f"❌ Docling test failed: {e}")

if __name__ == "__main__":
    main()