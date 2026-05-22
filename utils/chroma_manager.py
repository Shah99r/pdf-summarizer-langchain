import os
from typing import List
from langchain_chroma import Chroma
from langchain_core.documents import Document
from app.models import embeddings_models

VECTOR_DB_PATH = "./vector_store"

class ChromaManager:
    def __init__(self, persist_directory: str = VECTOR_DB_PATH):
        self.persist_directory = persist_directory
        self.embedding_model = embeddings_models["mxbai-embed-large"]

    def check_if_db_exists(self):
        if os.path.exists(self.persist_directory):
            return True
        return False

    def create_vector_store(self, documents: List[Document]):
        """
        Embed documents and store them in Chroma vector DB.
        """
        vector_db = Chroma.from_documents(
            documents,
            embedding=self.embedding_model,
            persist_directory=self.persist_directory
        )
        return vector_db

    def load_vector_store(self):
        """
        Load existing Chroma vector DB.
        """
        if not os.path.exists(self.persist_directory):
            raise ValueError("Vector DB not found. Run ingestion first.")

        vector_db = Chroma(
            persist_directory=self.persist_directory,
            embedding_function=self.embedding_model
        )
        return vector_db