from controller.summarizing_engine import Summarizer
from langchain_ollama import OllamaLLM
from langchain_ollama import OllamaEmbeddings

ai_models = {
    "llama3.2_temp_0.3": OllamaLLM(model="llama3.2", temperature=0.3, num_predict=500),
    "llama3.2_temp_0": OllamaLLM(model="llama3.2", temperature=0.0, num_predict=5)
}

embeddings_models = {
    "mxbai-embed-large": OllamaEmbeddings(model="mxbai-embed-large")
}

INTENT_LLM = "llama3.2_temp_0"
SUMMARIZER_LLM = "llama3.2_temp_0.3"
SUMMARIZER_EMBEDDING_MODEL = "mxbai-embed-large"
RAG_PIPELINE_LLM = "llama3.2_temp_0.3"
SUMMARY_RESPONSE_LLM = "llama3.2_temp_0.3"