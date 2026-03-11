"""
Vector Store Module
Handles embeddings initialization and ChromaDB management with intelligent
database lifecycle (create if new, load if exists).
Strictly uses 384-dimensional local embeddings with auto-cleanup on dimension mismatch.
"""

import os
import shutil
import struct
import sqlite3
import streamlit as st
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma


@st.cache_resource
def initialize_embeddings():
    """
    Initialize a local multilingual embedding model using HuggingFace.
    Uses the sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 model (384 dims).
    Works well for Thai and many other languages. Requires no API key.

    The decorator ensures the 400MB+ model is loaded only once per Streamlit
    session; subsequent calls return the cached instance, keeping the UI
    responsive and avoiding repeated downloads.
    
    Returns:
        HuggingFaceEmbeddings: Initialized local embedding model (384 dimensions)
    """
    try:
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        )
        print("✓ HuggingFaceEmbeddings initialized (paraphrase-multilingual-MiniLM-L12-v2, 384 dims)")
        return embeddings
    except Exception as e:
        raise ValueError(f"❌ Error initializing HuggingFace embeddings: {str(e)}")


def get_or_create_vector_store(db_path="./chroma_db", chunked_documents=None, embeddings=None):
    """
    CRITICAL: Intelligent vector store management with dimension safety.
    If database exists, load it from disk. If not, create it from documents.
    
    Dimension Safety:
    - Checks existing DB dimension (expected 384)
    - If dimension mismatch detected, auto-deletes incompatible DB and rebuilds fresh
    
    Key Features:
    - Validates embeddings parameter
    - Checks if ChromaDB already exists on disk
    - Compares existing DB dimension to expected 384 dims
    - Auto-cleanup on dimension mismatch
    - Loads existing DB if present (skips re-embedding)
    - Creates new DB only if documents provided and DB doesn't exist
    - Automatically persists (Chroma v0.4.x+ auto-persist)
    
    Args:
        db_path (str): Path where ChromaDB will be stored/loaded (default: ./chroma_db)
        chunked_documents (list, optional): Chunked documents for creating/appending to DB
        embeddings: HuggingFaceEmbeddings object (384 dims) required for both create and load
        
    Returns:
        Chroma: Initialized Chroma vector store
        
    Raises:
        ValueError: If attempting to load non-existent DB without documents
        Exception: If vector store operations fail
    """
    
    if embeddings is None:
        raise ValueError("❌ embeddings parameter is required")

    def _get_db_dim(path):
        """Extract vector dimension from existing database."""
        try:
            fn = os.path.join(path, "chroma.sqlite3")
            if not os.path.exists(fn):
                return None
            conn = sqlite3.connect(fn)
            cur = conn.cursor()
            try:
                cur.execute('SELECT embedding FROM embeddings_queue LIMIT 1')
                row = cur.fetchone()
                if row and row[0] is not None:
                    dim = len(row[0]) // struct.calcsize("f")
                    return dim
            finally:
                conn.close()
        except Exception:
            pass
        return None

    try:
        db_exists = os.path.exists(db_path) and os.path.isdir(db_path)

        # Check dimension safety before loading
        if db_exists:
            existing_dim = _get_db_dim(db_path)
            expected_dim = 384
            
            if existing_dim and existing_dim != expected_dim:
                print(f"⚠️ DIMENSION MISMATCH: stored={existing_dim} dims vs expected={expected_dim} dims")
                print(f"🔄 Auto-cleaning: Removing incompatible database...")
                try:
                    shutil.rmtree(db_path, ignore_errors=True)
                    print(f"✓ Old database deleted successfully")
                except Exception as e:
                    print(f"❌ Error deleting database: {e}")
                db_exists = False

        if db_exists:
            print(f"✓ Existing ChromaDB found at: {os.path.abspath(db_path)}")
            print(f"✓ Loading vector store from disk...")
            
            try:
                vector_store = Chroma(
                    persist_directory=db_path,
                    embedding_function=embeddings,
                    collection_name="documents"
                )
            except Exception as e:
                print(f"❌ Error loading vector store: {e}")
                print(f"🔄 Auto-cleaning: Removing corrupted database...")
                try:
                    shutil.rmtree(db_path, ignore_errors=True)
                except Exception:
                    pass
                raise ValueError(f"Failed to load vector store and auto-cleanup failed: {e}")

            # Append new documents if provided
            if chunked_documents:
                print(f"✓ Appending {len(chunked_documents)} new chunks to existing database...")
                vector_store.add_documents(documents=chunked_documents)
                print(f"✓ New documents embedded and added successfully!")

            collection = vector_store._collection
            doc_count = collection.count() if hasattr(collection, "count") else "unknown"
            print(f"✓ Documents currently in store: {doc_count}")

            return vector_store

        else:
            # Database doesn't exist - need documents to create it
            if chunked_documents is None:
                raise ValueError(
                    f"❌ ChromaDB not found at {db_path}\n"
                    f"Please provide chunked_documents to create a new database"
                )

            print(f"✓ Creating new ChromaDB at: {os.path.abspath(db_path)}")
            print(f"✓ Embedding {len(chunked_documents)} chunks with local HuggingFace (384 dims)...")

            try:
                vector_store = Chroma.from_documents(
                    documents=chunked_documents,
                    embedding=embeddings,
                    persist_directory=db_path,
                    collection_name="documents"
                )
            except Exception as e:
                print(f"❌ Error creating vector store: {e}")
                try:
                    shutil.rmtree(db_path, ignore_errors=True)
                except Exception:
                    pass
                raise

            print(f"✓ ChromaDB created and persisted successfully")
            print(f"✓ Database location: {os.path.abspath(db_path)}")
            print(f"✓ Total chunks embedded: {len(chunked_documents)}")

            return vector_store

    except ValueError as e:
        raise e
    except Exception as e:
        raise Exception(f"❌ Unexpected error with vector store: {str(e)}")



def retrieve_similar_documents(vector_store, query, k=3):
    """
    Retrieve the top k most similar documents from the vector store
    based on semantic similarity with the query.
    
    Args:
        vector_store (Chroma): The Chroma vector store instance
        query (str): The search query in natural language
        k (int): Number of top results to retrieve (default: 3)
        
    Returns:
        list: List of top-k Document objects sorted by similarity
        
    Raises:
        ValueError: If query is empty or invalid
        Exception: If similarity search fails
    """
    
    # Validate query
    if not query or not isinstance(query, str):
        raise ValueError("❌ Query must be a non-empty string")
    
    try:
        # Perform similarity search on the vector store
        # Chroma embeds the query using the same embedding function and finds nearest neighbors
        results = vector_store.similarity_search(query, k=k)
        
        if not results:
            print(f"⚠ No similar documents found for query: '{query}'")
        
        return results
    
    except Exception as e:
        raise Exception(f"❌ Error during retrieval: {str(e)}")


def print_retrieval_results(query, results):
    """
    Pretty-print the retrieved documents with formatting and metadata.
    
    Args:
        query (str): The original search query
        results (list): List of retrieved Document objects
    """
    print("\n" + "="*80)
    print(f"📋 RETRIEVAL RESULTS")
    print("="*80)
    print(f"Query: '{query}'")
    print(f"Retrieved: {len(results)} document(s)\n")
    
    for i, doc in enumerate(results, 1):
        print(f"\n--- Document {i} ---")
        print(f"Content:\n{doc.page_content[:500]}")
        if len(doc.page_content) > 500:
            print("...")
        
        # Print metadata if available
        if doc.metadata:
            print(f"\nMetadata:")
            for key, value in doc.metadata.items():
                print(f"  {key}: {value}")
    
    print("\n" + "="*80 + "\n")