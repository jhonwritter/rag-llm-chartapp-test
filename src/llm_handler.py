from langchain_groq import ChatGroq
from config import Config
import os

class LLMHandler:
    def __init__(self):
        self.llm = None
        self.initialize_llm()
    
    def initialize_llm(self):
        self.llm = ChatGroq(
            model="llama-3.3-70b-versatile",       # or "mixtral-8x7b-32768", "gemma2-9b-it"
            temperature=Config.TEMPERATURE,
            max_tokens=Config.MAX_TOKENS,
            api_key=os.getenv("GROQ_API_KEY")
        )
    
    def generate(self, prompt):
        return self.llm.invoke(prompt).content