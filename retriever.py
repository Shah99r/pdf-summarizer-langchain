import os
from dotenv import load_dotenv
from typing import List
from marker.converters.pdf import PdfConverter
from marker.models import create_model_dict
from marker.output import text_from_rendered
import re
# from pypdf import PdfWriter, PdfReader
import tempfile
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()
VECTOR_DB_PATH = "./vector_store"
pdf_path = "22-Cells-in-Nuremberg.pdf"
embeddings = OllamaEmbeddings(model="mxbai-embed-large")


# _converter = None

def get_converter():
    global _converter
    if _converter is None:
        _converter = PdfConverter(
            artifact_dict=create_model_dict(),
            config={
                "force_ocr": True,
                "output_format": "markdown",
                "paginate_output": True,
                "page_range": "17-37",
            }
        )
    return _converter


def extract_documents() -> list[Document]:
    converter = PdfConverter(
        artifact_dict=create_model_dict(),
        config={
            "force_ocr": True,
            "output_format": "markdown",
            "paginate_output": True,
            "page_range": list(range(30, 33)),
        }
    )
    documents = []
    rendered = converter(pdf_path)
    text, _, images = text_from_rendered(rendered)
    print(f"Raw extracted text length: {len(text)}")

    # Marker paginated output often inserts separators like:
    # \n\n{30}------------------------------------------------\n\n
    pages = re.split(r'\n\n\{\d+\}\s*-+\n\n', text)
    if len(pages) == 1:
        pages = re.split(r'\n\n\d+\s*-+\n\n', text)

    print(f"Detected page chunks: {len(pages)}")

    for i, page_text in enumerate(pages):
        page_text = page_text.strip()
        if not page_text:
            print(f"Skipping empty page chunk {i+30}")
            continue

        print(f"Appending page {i+30} with {len(page_text)} chars to documents")
        documents.append(
            Document(
                page_content=page_text,
                metadata={
                    "source": os.path.basename(pdf_path),
                    "page": i + 30,
                },
            )
        )
        print(f"--- Page {30 + i} ---")
        print(page_text)
        print()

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

