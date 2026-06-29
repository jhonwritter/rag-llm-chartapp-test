from langchain.document_loaders import (
    PyPDFLoader,
    WebBaseLoader,
    UnstructuredFileLoader
)
from typing import List
import os
import logging
from urllib.parse import urlparse
import requests
from io import BytesIO

class DocumentLoader:
    @staticmethod
    def is_url(string):
        try:
            result = urlparse(string)
            return all([result.scheme, result.netloc])
        except:
            return False

    @staticmethod
    def load_pdf_from_url(url: str):
        """Special loader for PDF URLs that preserves the original URL"""
        try:
            response = requests.get(url)
            response.raise_for_status()
            
            # Save to temporary file
            temp_path = f"temp_{os.path.basename(url)}"
            with open(temp_path, 'wb') as f:
                f.write(response.content)
            
            # Load with PyPDFLoader
            loader = PyPDFLoader(temp_path)
            docs = loader.load()
            
            # Set metadata to original URL
            for doc in docs:
                doc.metadata["source"] = url
                doc.metadata["type"] = "pdf_url"
            
            # Clean up
            os.remove(temp_path)
            return docs
        except Exception as e:
            logging.error(f"Error loading PDF from URL {url}: {e}")
            return []

    @staticmethod
    def load_documents(pdf_paths: List[str] = None, url_paths: List[str] = None):
        documents = []
        
        # Load local PDFs
        if pdf_paths:
            for pdf_path in pdf_paths:
                try:
                    
                    if pdf_path.startswith(('http://', 'https://')):
                        # Handle PDF URLs differently
                        docs = DocumentLoader.load_pdf_from_url(pdf_path)
                        documents.extend(docs)
                    elif os.path.exists(pdf_path):
                        # Regular local PDF
                        loader = PyPDFLoader(pdf_path)
                        loaded_docs = loader.load()
                        for doc in loaded_docs:
                            doc.metadata["source"] = pdf_path
                            doc.metadata["type"] = "pdf"
                        documents.extend(loaded_docs)
                except Exception as e:
                    logging.error(f"Error loading PDF {pdf_path}: {e}")
        
        # Load web pages
        if url_paths:
            urls = []
            for url_path in url_paths:
                try:
                    if os.path.exists(url_path):
                        with open(url_path, 'r') as f:
                            for line in f:
                                line = line.strip()
                                if DocumentLoader.is_url(line) and not line.lower().endswith('.pdf'):
                                    urls.append(line)
                    elif DocumentLoader.is_url(url_path) and not url_path.lower().endswith('.pdf'):
                        urls.append(url_path)
                except Exception as e:
                    logging.error(f"Error processing URL source {url_path}: {e}")
            
            if urls:
                try:
                    loader = WebBaseLoader(urls)
                    loaded_docs = loader.load()
                    for doc in loaded_docs:
                        doc.metadata["type"] = "web"
                    documents.extend(loaded_docs)
                except Exception as e:
                    logging.error(f"Error loading web URLs: {e}")
        
        return documents