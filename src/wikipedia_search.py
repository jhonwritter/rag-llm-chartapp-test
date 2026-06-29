import wikipediaapi
import time
import logging
from typing import List, Tuple
from langchain.schema import Document
from config import Config


class WikipediaSearch:
    def __init__(self):
        self.max_chars = 2000
        self.max_retries = 2
        self.retry_delay = 1.5

        # User-Agent is set at construction — no session patching needed
        self.wiki = wikipediaapi.Wikipedia(
            user_agent=(
                "FCBInsight/1.0 (First Citizens Bank internal RAG demo; "
                "contact: anup.sam44@gmail.com)"
            ),
            language="en",
            extract_format=wikipediaapi.ExtractFormat.WIKI,
        )

    def _search_titles(self, query: str, top_k: int) -> List[str]:
        """Search Wikipedia and return a list of page titles."""
        last_error = None
        for attempt in range(1, self.max_retries + 1):
            try:
                # 'limit' not 'results', returns SearchResults object
                results = self.wiki.search(query, limit=top_k)
                return list(results.pages.keys())   # keys are page titles
            except Exception as e:
                last_error = e
                logging.warning(
                    f"Wikipedia search attempt {attempt}/{self.max_retries} "
                    f"failed for query='{query}': {type(e).__name__}: {e}"
                )
                if attempt < self.max_retries:
                    time.sleep(self.retry_delay)

        logging.error(
            f"Wikipedia search error after {self.max_retries} attempts "
            f"for query='{query}': {type(last_error).__name__}: {last_error}"
        )
        return []

    def search(self, query: str, top_k: int = 3) -> Tuple[List[Document], List[str]]:
        documents = []
        sources = []

        titles = self._search_titles(query, top_k)
        if not titles:
            return [], []

        for title in titles:
            try:
                page = self.wiki.page(title)
                if not page.exists():
                    logging.info(f"Wikipedia page not found: '{title}' — skipping")
                    continue

                doc = Document(
                    page_content=page.text[:self.max_chars],
                    metadata={
                        "source": f"Wikipedia: {page.fullurl}",
                        "title": page.title,
                        "url": page.fullurl,
                    }
                )
                documents.append(doc)
                sources.append(page.fullurl)

            except Exception as e:
                logging.warning(
                    f"Wikipedia page fetch failed for '{title}': "
                    f"{type(e).__name__}: {e}"
                )
                continue

        return documents, list(set(sources))

    def get_page(self, page_title: str) -> Document | None:
        try:
            page = self.wiki.page(page_title)
            if not page.exists():
                logging.error(f"Wikipedia page not found: '{page_title}'")
                return None
            return Document(
                page_content=page.text[:self.max_chars],
                metadata={
                    "source": f"Wikipedia: {page.fullurl}",
                    "title": page.title,
                    "url": page.fullurl,
                }
            )
        except Exception as e:
            logging.error(f"Wikipedia page error for '{page_title}': {e}")
            return None