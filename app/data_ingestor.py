from controller.data_ingestion import DataIngestion
from app.vector_db import chroma_connector
ingestor = DataIngestion(pdf_path = "22-Cells-in-Nuremberg.pdf", chroma_connector = chroma_connector)