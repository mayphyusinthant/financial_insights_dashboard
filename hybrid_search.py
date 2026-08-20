import os
import pickle
import warnings
from typing import List, Dict, Any, Optional

# Silence non-critical deprecation warnings in terminal
warnings.filterwarnings("ignore", category=DeprecationWarning)

from langchain_core.documents import Document

# Sparse Retriever (Keyword Search)
from langchain_community.retrievers import BM25Retriever

# Ensemble Retriever (Hybrid Search RRF)
from langchain_classic.retrievers import EnsembleRetriever

# Dense Vector Stores & Embeddings
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

# Import PDF processing helpers from ingestion.py
from ingestion import process_and_chunk_pdf, load_chunks_from_json, save_chunks_to_json

class HybridSearchEngine:
    def __init__(
        self,
        persist_directory: str = "./chroma_db",
        bm25_path: str = "./bm25_index.pkl",
    ):
        self.persist_directory = persist_directory
        self.bm25_path = bm25_path
        
       
        self.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

        # 2. Initialize Persistent ChromaDB Store
        self.vectorstore = Chroma(
            collection_name="financial_reports",
            embedding_function=self.embeddings,
            persist_directory=self.persist_directory
        )
        
        # 3. Load or initialize BM25 retriever
        self.bm25_retriever: Optional[BM25Retriever] = None
        self.all_documents: List[Document] = []
        self._load_bm25_state()

    def index_documents(self, new_documents: List[Document]):
        """
        Indexes new document chunks into both ChromaDB and BM25.
        Called by Phase 4's POST /upload endpoint.
        """
        if not new_documents:
            return

        print(f"📦 Indexing {len(new_documents)} chunks into ChromaDB...")
        self.vectorstore.add_documents(new_documents)

        # Update in-memory document list for BM25
        self.all_documents.extend(new_documents)
        
        print("🔍 Rebuilding BM25 keyword index...")
        self.bm25_retriever = BM25Retriever.from_documents(self.all_documents)
        
        # Save updated BM25 state to disk
        self._save_bm25_state()
        print("✅ Document indexing complete!")

    def get_retriever(self, top_k: int = 5) -> EnsembleRetriever:
        """
        Builds the Hybrid Ensemble Retriever (BM25 + Chroma Vector) using RRF.
        Called by Phase 4's POST /query endpoint.
        """
        dense_retriever = self.vectorstore.as_retriever(search_kwargs={"k": top_k * 2})

        if self.bm25_retriever is None:
            # Fallback if no BM25 index exists yet
            return dense_retriever

        self.bm25_retriever.k = top_k * 2

        # RRF (Reciprocal Rank Fusion) Ensemble Retriever
        hybrid_retriever = EnsembleRetriever(
            retrievers=[self.bm25_retriever, dense_retriever],
            weights=[0.5, 0.5]  # Equal weighting for keywords & semantic vectors
        )
        return hybrid_retriever

    def search(self, query: str, top_k: int = 5) -> List[Document]:
        """Runs the hybrid search and returns top-k matching chunks with metadata."""
        retriever = self.get_retriever(top_k=top_k)
        results = retriever.invoke(query)
        return results[:top_k]

    def _save_bm25_state(self):
        """Persists the BM25 document corpus to disk."""
        with open(self.bm25_path, "wb") as f:
            pickle.dump(self.all_documents, f)

    def _load_bm25_state(self):
        """Loads existing BM25 document corpus if it exists on disk."""
        if os.path.exists(self.bm25_path):
            try:
                with open(self.bm25_path, "rb") as f:
                    self.all_documents = pickle.load(f)
                if self.all_documents:
                    self.bm25_retriever = BM25Retriever.from_documents(self.all_documents)
            except Exception as e:
                print(f"Warning: Could not load BM25 index: {e}")


# =====================================================================
# Standalone Testing Block
# =====================================================================
if __name__ == "__main__":
    from ingestion import load_chunks_from_json, process_and_chunk_pdf

    search_engine = HybridSearchEngine()

    # Test indexing if JSON chunks exist
    if os.path.exists("tesla_chunks.json"):
        chunks = load_chunks_from_json("tesla_chunks.json")
        search_engine.index_documents(chunks)

        test_query = "What was Tesla's total revenues and operating income?"
        print(f"\n🔍 Querying: '{test_query}'\n")

        results = search_engine.search(test_query, top_k=3)

        for i, doc in enumerate(results, 1):
            print(f"--- Top Chunk #{i} ---")
            print(f"Source: {doc.metadata.get('source_file')} | Page: {doc.metadata.get('page_number', 'N/A')}")
            print(f"Content:\n{doc.page_content[:250]}...\n")