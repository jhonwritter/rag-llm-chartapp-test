import wikipedia
from typing import List, Tuple
from langchain.schema import Document
from config import Config
import logging

class WikipediaSearch_OLD:
    def __init__(self):
        wikipedia.set_lang("en")
        self.max_chars = 2000  # Limit text length per result
    
    def search(self, query: str, top_k: int = 3) -> Tuple[List[Document], List[str]]:
        try:
            # First get search results
            search_results = wikipedia.search(query, results=top_k)
            documents = []
            sources = []
            
            for title in search_results:
                try:
                    page = wikipedia.page(title, auto_suggest=False)
                    content = page.content[:self.max_chars]
                    
                    doc = Document(
                        page_content=content,
                        metadata={
                            "source": f"Wikipedia: {page.url}",
                            "title": page.title,
                            "url": page.url
                        }
                    )
                    documents.append(doc)
                    sources.append(page.url)
                except wikipedia.exceptions.PageError:
                    continue
            
            return documents, list(set(sources))
        except Exception as e:
            logging.error(f"Wikipedia search error: {e}")
            return [], []

    def get_page(self, page_title: str) -> Document:
        try:
            page = wikipedia.page(page_title, auto_suggest=False)
            return Document(
                page_content=page.content[:self.max_chars],
                metadata={
                    "source": f"Wikipedia: {page.url}",
                    "title": page.title,
                    "url": page.url
                }
            )
        except Exception as e:
            logging.error(f"Wikipedia page error: {e}")
            return None