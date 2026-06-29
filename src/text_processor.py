from langchain.text_splitter import RecursiveCharacterTextSplitter
from config import Config

class TextProcessor:
    def __init__(self):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=Config.CHUNK_SIZE,
            chunk_overlap=Config.CHUNK_OVERLAP,
            length_function=len
        )
    
    def split_documents(self, documents):
        return self.text_splitter.split_documents(documents)
    
    def clean_text(self, text):
        # Add any custom text cleaning logic here
        return text.strip()