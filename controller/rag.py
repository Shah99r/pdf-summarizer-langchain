from dotenv import load_dotenv
load_dotenv()
from app.vector_db import chroma_connector
from app.models import ai_models, RAG_PIPELINE_LLM
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from app.prompts import get_qa_prompt

class RAGPipeline:
    def __init__(self, retriever_k: int = 5):
        self.retriever_k = retriever_k
        self.LLM = ai_models[RAG_PIPELINE_LLM]
        self.QA_PROMPT = get_qa_prompt()

    def _get_retriever(self, k: int = 5):
        vector_db = chroma_connector.load_vector_store()
        retriever = vector_db.as_retriever(
            search_type="mmr", 
            search_kwargs={
                "k": k,
                "fetch_k": 30, 
                "lambda_mult": 0.7 
            }
        )
        return retriever

    @staticmethod
    def format_docs(docs):
        return "\n\n".join(
            f"(Page {doc.metadata.get('page', '?')})\n{doc.page_content}"
            for doc in docs
        )

    def get_rag_chain(self):
        retriever = self._get_retriever(self.retriever_k)

        rag_chain = (
            {
                "context": retriever | self.format_docs,
                "question": RunnablePassthrough(),
            }
            | self.QA_PROMPT
            | self.LLM
            | StrOutputParser()
        )
        return rag_chain
