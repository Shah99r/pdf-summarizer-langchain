import os
from dotenv import load_dotenv
from typing import List
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()
VECTOR_DB_PATH = "./vector_store"
pdf_path = "22-Cells-in-Nuremberg.pdf"
embeddings = OllamaEmbeddings(model="mxbai-embed-large")

def extract_documents():
    """
    Load PDF and convert into LangChain Documents efficiently.
    """
    loader = PyPDFLoader(pdf_path)

    pages = loader.load()

    documents = []

    for page in pages:
        text = page.page_content.strip()

        if not text:
            continue

        metadata = {
            "source": "22 Cells in Nuremberg",
            "page": page.metadata.get("page", 0)
        }

        documents.append(
            Document(
                page_content=text,
                metadata=metadata
            )
        )

    return documents


def split_documents(documents: List[Document]) -> List[Document]:
    """
    Split documents into smaller chunks for better embeddings.
    """

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,     
        chunk_overlap=200,   
        separators=["\n\n", "\n", ".", " ", ""]
    )

    split_docs = text_splitter.split_documents(documents)

    return split_docs


def create_vector_store(documents: List[Document]):
    """
    Embed documents and store them in Chroma vector DB.
    """

    vector_db = Chroma.from_documents(
        documents,
        embedding=embeddings,
        persist_directory=VECTOR_DB_PATH
    )

    return vector_db


def load_vector_store():
    """
    Load existing Chroma vector DB.
    """

    if not os.path.exists(VECTOR_DB_PATH):
        raise ValueError("Vector DB not found. Run ingestion first.")

    vector_db = Chroma(
        persist_directory=VECTOR_DB_PATH,
        embedding_function=embeddings
    )

    return vector_db


def get_retriever(k: int = 5):
    """
    Return LangChain retriever.
    """

    vector_db = load_vector_store()

    retriever = vector_db.as_retriever(
        search_type="mmr", 
        search_kwargs={
            "k": k,
            "fetch_k": 30, 
            "lambda_mult": 0.7 
        }
    )

    return retriever

