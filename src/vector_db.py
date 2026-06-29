from langchain.vectorstores import FAISS, Chroma
from langchain.schema import Document
from config import Config
from embeddings import EmbeddingGenerator
import os

class VectorDatabase:
    def __init__(self):
        self.embedder = EmbeddingGenerator()
        self.vector_store = None
        self.db_type = Config.VECTOR_STORE.lower()
        self.db_path = Config.VECTOR_DB_PATH
        
        if not os.path.exists(self.db_path):
            os.makedirs(self.db_path)
    
    def create_vector_store(self, documents):
        if self.db_type == "faiss":
            self.vector_store = FAISS.from_documents(
                documents,
                self.embedder.model
            )
            self.vector_store.save_local(self.db_path)
        elif self.db_type == "chroma":
            self.vector_store = Chroma.from_documents(
                documents,
                self.embedder.model,
                persist_directory=self.db_path
            )
        else:
            raise ValueError(f"Unsupported vector store type: {self.db_type}")
        
        return self.vector_store
    
    def load_vector_store(self):
        if self.db_type == "faiss":
            self.vector_store = FAISS.load_local(
                self.db_path,
                self.embedder.model
            )
        elif self.db_type == "chroma":
            self.vector_store = Chroma(
                persist_directory=self.db_path,
                embedding_function=self.embedder.model
            )
        return self.vector_store
    
    def similarity_search(self, query, k=3):
        return self.vector_store.similarity_search(query, k=k)