import os
import re
from typing import List, Optional
from marker.converters.pdf import PdfConverter
from marker.models import create_model_dict
from marker.output import text_from_rendered
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

class DataIngestion:
    def __init__(
        self,
        pdf_path: str,
        chroma_connector,
        page_range_extract: Optional[List[int]] = None,
        page_range_converter: str = "17-37"
    ):
        """
        Args:
            pdf_path: Path to the PDF file to ingest.
            page_range_extract: List of pages to extract, e.g. [30, 31, 32]
            page_range_converter: String page range for converter instance, e.g. "17-37"
        """
        self.pdf_path = pdf_path
        self.page_range_extract = page_range_extract if page_range_extract is not None else list(range(30, 33))
        self.page_range_converter = page_range_converter
        self._converter = None
        self.chroma_connector = chroma_connector

    def get_converter(self):
        if self._converter is None:
            self._converter = PdfConverter(
                artifact_dict=create_model_dict(),
                config={
                    "force_ocr": True,
                    "output_format": "markdown",
                    "paginate_output": True,
                    "page_range": self.page_range_converter,
                }
            )
        return self._converter

    def extract_documents(self) -> List[Document]:
        converter = PdfConverter(
            artifact_dict=create_model_dict(),
            config={
                "force_ocr": True,
                "output_format": "markdown",
                "paginate_output": True,
                "page_range": self.page_range_extract,
            }
        )
        documents = []
        rendered = converter(self.pdf_path)
        text, _, images = text_from_rendered(rendered)
        print(f"Raw extracted text length: {len(text)}")

        # Marker paginated output often inserts separators like:
        # \n\n{30}------------------------------------------------\n\n
        pages = re.split(r'\n\n\{\d+\}\s*-+\n\n', text)
        if len(pages) == 1:
            pages = re.split(r'\n\n\d+\s*-+\n\n', text)

        print(f"Detected page chunks: {len(pages)}")

        page_start = self.page_range_extract[0] if self.page_range_extract else 0
        for i, page_text in enumerate(pages):
            page_text = page_text.strip()
            page_num = page_start + i
            if not page_text:
                print(f"Skipping empty page chunk {page_num}")
                continue

            print(f"Appending page {page_num} with {len(page_text)} chars to documents")
            documents.append(
                Document(
                    page_content=page_text,
                    metadata={
                        "source": os.path.basename(self.pdf_path),
                        "page": page_num,
                    },
                )
            )
            print(f"--- Page {page_num} ---")
            print(page_text)
            print()

        return documents

    def split_documents(self, documents: List[Document]) -> List[Document]:
        """
        Split documents into smaller chunks for better embeddings.

        Args:
            documents: List of LangChain Document objects.

        Returns:
            List of split Document objects.
        """
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,     
            chunk_overlap=200,   
            separators=["\n\n", "\n", ".", " ", ""]
        )
        split_docs = text_splitter.split_documents(documents)
        return split_docs

    def initialize_vector_db(self):
        if not self.chroma_connector.check_if_db_exists():
            print("Creating vector database from PDF...")
            documents = self.extract_documents()
            print(f'Extracted {len(documents)} documents..')
            split_docs = self.split_documents(documents)
            print(f"Split documents into {len(split_docs)} parts")
            self.chroma_connector.create_vector_store(split_docs)
            print("Vector DB created.\n")
            return True
