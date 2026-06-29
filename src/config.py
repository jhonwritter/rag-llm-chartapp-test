import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    # Model configurations
    EMBEDDING_MODEL = "sentence-transformers/all-mpnet-base-v2"
    # LLM_MODEL = "llama-2-7b-chat.Q4_K_M.gguf"
    # LLM_MODEL_URL = "https://huggingface.co/TheBloke/Llama-2-7B-Chat-GGUF/resolve/main/llama-2-7b-chat.Q4_K_M.gguf"
    PDF_PATHS = [
        "data/fcb-privacy-statement.pdf",
        "https://www.firstcitizens.com/content/dam/firstcitizens/pdfs/wealth/disclosures/fcam-account-cash-sweep-program.pdf",
        "https://www.firstcitizens.com/content/dam/firstcitizens/pdfs/wealth/disclosures/fcam-firm-brochure-form-adv-part-2a.pdf",
        "https://www.firstcitizens.com/content/dam/firstcitizens/pdfs/wealth/disclosures/fcam-wrap-brochure-form-adv-part-2a.pdf",
        "https://www.firstcitizens.com/content/dam/firstcitizens/pdfs/wealth/disclosures/fcam-form-crs-customer-relationship-summary.pdf"
    ]
    URL_PATHS = [
        "data/website_urls.txt",  # File containing URLs
    ]
    
    # Model configurations
    EMBEDDING_MODEL = "sentence-transformers/all-mpnet-base-v2"
    LLM_MODEL = "llama-2-7b-chat.Q4_K_M.gguf"
    
    # Text processing
    CHUNK_SIZE = 512
    CHUNK_OVERLAP = 50
    
    # Vector database
    VECTOR_STORE = "faiss"  # Options: "faiss" or "chroma"
    VECTOR_DB_PATH = "vector_store"
    
    # Document paths
    DATA_DIR = "data"
    DOCUMENT_SOURCES = [
        os.path.join(DATA_DIR, "example.pdf"),
        os.path.join(DATA_DIR, "sample.txt"),
        os.path.join(DATA_DIR, "website_urls.txt")
    ]
    
    # LLM parameters
    TEMPERATURE = 0.7
    MAX_TOKENS = 1024
    CONTEXT_WINDOW = 2048