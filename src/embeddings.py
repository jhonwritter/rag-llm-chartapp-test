from langchain.embeddings import HuggingFaceEmbeddings
from config import Config

class EmbeddingGenerator:
    def __init__(self):
        self.model = HuggingFaceEmbeddings(
            model_name=Config.EMBEDDING_MODEL,
            model_kwargs={'device': 'cpu'}
        )
    
    def generate_embeddings(self, texts):
        return self.model.embed_documents(texts)
    
    def generate_embedding(self, text):
        return self.model.embed_query(text)