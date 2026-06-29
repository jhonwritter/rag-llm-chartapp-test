from vector_db import VectorDatabase
from llm_handler import LLMHandler
from wikipedia_search import WikipediaSearch
from config import Config
from document_loader import DocumentLoader
from text_processor import TextProcessor
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
import logging
import os

class RAGPipeline:
    def __init__(self):
        self.vector_db = VectorDatabase()
        self.llm = LLMHandler()
        self.wikipedia = WikipediaSearch()
        self.qa_chain = None
        self.initialize_pipeline()
    
    def initialize_pipeline(self):
        # Load or create vector store
        try:
            vector_store = self.vector_db.load_vector_store()
        except:
            # Load documents from multiple sources
            documents = DocumentLoader.load_documents(
                pdf_paths=Config.PDF_PATHS,
                url_paths=Config.URL_PATHS
            )
            
            if not documents:
                raise ValueError("No documents were loaded. Check your file paths.")
            
            # Process documents
            processor = TextProcessor()
            split_docs = processor.split_documents(documents)
            
            # Create vector store
            vector_store = self.vector_db.create_vector_store(split_docs)
        
        # Create prompt template
        prompt_template = """Use the following context to answer the question.
        If you don't know the answer, say you don't know. Don't make up answers.

        Context: {context}

        Question: {question}
        Answer:"""
        
        PROMPT = PromptTemplate(
            template=prompt_template,
            input_variables=["context", "question"]
        )
        
        # Create retrieval chain
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm.llm,
            chain_type="stuff",
            retriever=vector_store.as_retriever(search_kwargs={"k": 3}),
            chain_type_kwargs={"prompt": PROMPT},
            return_source_documents=True
        )
    
    def query(self, question, use_wikipedia):
        # First try local documents
        local_answer, local_sources = self._query_local(question)
        
        if use_wikipedia:
            # Then try Wikipedia
            wiki_answer, wiki_sources = self._query_wikipedia(question)
            
            # Combine results
            if wiki_answer and not local_answer:
                return wiki_answer, wiki_sources
            elif local_answer and wiki_answer:
                combined = f"<b>From your documents:</b>\n{local_answer}\n\n<b>From Wikipedia:</b>\n{wiki_answer}"
                return combined, local_sources + wiki_sources
        
        return local_answer or "I couldn't find an answer.", local_sources
    
    def _query_local(self, question):
        try:
            result = self.qa_chain.invoke({"query": question})
            answer = result["result"]
        
            # Process sources with better formatting
            sources = []
            for doc in result["source_documents"]:
                source = doc.metadata.get("source", "Unknown source")
            if doc.metadata.get("type") == "pdf_url":
                sources.append(f"PDF from: {source}")
            elif doc.metadata.get("type") == "pdf":
                sources.append(f"Local PDF: {os.path.basename(source)}")
            else:
                sources.append(f"Web page: {source}")
        
            # Remove duplicates while preserving order
            seen = set()
            unique_sources = []
            for src in sources:
                if src not in seen:
                    seen.add(src)
                    unique_sources.append(src)
            
            return answer, unique_sources
        except Exception as e:
            logging.error(f"Local query error: {e}")
            return None, []
    


    def _query_wikipedia(self, question):
        try:
            docs, sources = self.wikipedia.search(question)
            if not docs:
                return None, []
            
            # Create temporary vector store
            from embeddings import EmbeddingGenerator
            embedder = EmbeddingGenerator()
            
            if Config.VECTOR_STORE == "faiss":
                from langchain.vectorstores import FAISS
                vector_store = FAISS.from_documents(docs, embedder.model)
            else:
                from langchain.vectorstores import Chroma
                vector_store = Chroma.from_documents(docs, embedder.model)
            
            # Create temporary QA chain
            prompt_template = """Use Wikipedia excerpts to answer the question.
            Be concise and accurate. Cite sources.

            {context}

            Question: {question}
            Wikipedia Answer:"""
            
            PROMPT = PromptTemplate(
                template=prompt_template,
                input_variables=["context", "question"]
            )
            
            qa_chain = RetrievalQA.from_chain_type(
                llm=self.llm.llm,
                chain_type="stuff",
                retriever=vector_store.as_retriever(search_kwargs={"k": 2}),
                chain_type_kwargs={"prompt": PROMPT},
                return_source_documents=True
            )
            
            result = qa_chain.invoke({"query": question})
            answer = result["result"]
            return answer, sources
        except Exception as e:
            logging.error(f"Wikipedia query error: {e}")
            return None, []