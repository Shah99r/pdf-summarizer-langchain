from dotenv import load_dotenv
import os
import chainlit as cl
from retriever import extract_documents, split_documents, create_vector_store, get_retriever
from summarize import generate_cluster_summaries
from langchain_ollama import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langfuse.langchain import CallbackHandler
from langfuse import Langfuse

load_dotenv()
langfuse = Langfuse()
VECTOR_DB_PATH = "./vector_store"
pdf_path = "22-Cells-in-Nuremberg.pdf"

# ── Vector store bootstrap (runs once at startup) ──────────────────────────────

if not os.path.exists(VECTOR_DB_PATH):
    print("Creating vector database from PDF...")
    documents = extract_documents()
    print(f'Extracted {len(documents)} documents..')
    split_docs = split_documents(documents)
    print(f"Split documents into {len(split_docs)} parts")
    create_vector_store(split_docs)
    print("Vector DB created.\n")


# ── Shared components (langchain) ──────────────────────────────────────────────────────────

retriever = get_retriever(k=5)

LLM = OllamaLLM(model="llama3.2", temperature=0.3, num_predict=500)

langfuse_handler = CallbackHandler()

classifier_llm = OllamaLLM(model="llama3.2", temperature=0.0, num_predict=5)

# Module-level summary cache — survives across user sessions in the same process
_cached_summaries: list[str] | None = None


# ── Intent detection ───────────────────────────────────────────────────────────

INTENT_PROMPT = langfuse.get_prompt("intent_prompt")
INTENT_PROMPT = INTENT_PROMPT.get_langchain_prompt()
INTENT_PROMPT = ChatPromptTemplate.from_template(INTENT_PROMPT)


def detect_intent(question: str) -> str:
    raw = classifier_llm.invoke(INTENT_PROMPT.format(question=question))
    return "SUMMARY" if "SUMMARY" in raw.strip().upper() else "QA"


# ── Prompts & chain ────────────────────────────────────────────────────────────
SUMMARY_PROMPT = langfuse.get_prompt("summary_prompt")
SUMMARY_PROMPT = SUMMARY_PROMPT.get_langchain_prompt()
SUMMARY_PROMPT = ChatPromptTemplate.from_template(SUMMARY_PROMPT)

QA_PROMPT = langfuse.get_prompt("qa_prompt")
QA_PROMPT = QA_PROMPT.get_langchain_prompt()
QA_PROMPT = ChatPromptTemplate.from_template(QA_PROMPT)


def format_docs(docs):
    return "\n\n".join(
        f"(Page {doc.metadata.get('page', '?')})\n{doc.page_content}"
        for doc in docs
    )


rag_chain = (
    {
        "context": retriever | format_docs,
        "question": RunnablePassthrough(),
    }
    | QA_PROMPT
    | LLM
    | StrOutputParser()
)


# ── Chainlit hooks ─────────────────────────────────────────────────────────────

@cl.on_chat_start
async def on_chat_start():
    """
    Called once when a user opens the chat.
    Send a welcome message and store the chain on the session so each
    user gets an isolated copy (important if you later add memory).
    """
    cl.user_session.set("rag_chain", rag_chain)

    await cl.Message(
        content=(
            "📖 **Book Assistant** is ready!\n\n"
            "Ask me anything about the book, or say **'summarize'** "
            "to get a full overview."
        )
    ).send()


@cl.on_message
async def on_message(message: cl.Message):
    """
    Called on every user message.
    """
    global _cached_summaries

    question = message.content.strip()
    intent = detect_intent(question)

    # Show a typing indicator while we work
    async with cl.Step(name=f"Intent → {intent}", show_input=False) as step:
        step.output = f"Detected intent: **{intent}**"

    if intent == "SUMMARY":
        # Summary can take a while — show a persistent status message
        status_msg = cl.Message(content="⏳ Generating book summary, please wait...")
        await status_msg.send()

        if _cached_summaries is None:
            _cached_summaries = await cl.make_async(generate_cluster_summaries)(
                n_clusters=5,
                top_k=3,
                callbacks=[langfuse_handler],
            )

        combined = "\n\n".join(
            f"[Section {i + 1}]: {s}" for i, s in enumerate(_cached_summaries)
        )
        synthesis_prompt = SUMMARY_PROMPT.format(
            n=len(_cached_summaries),
            summaries=combined,
        )

        response = await cl.make_async(LLM.invoke)(
            synthesis_prompt,
            config={
                "callbacks": [langfuse_handler],
                "run_name": "summarize_synthesis",
            },
        )

        # Replace the "please wait" message with the actual answer
        await status_msg.remove()
        await cl.Message(content=response.strip()).send()

    else:
        # Stream the RAG response token by token
        chain = cl.user_session.get("rag_chain")
        response_msg = cl.Message(content="")
        await response_msg.send()

        async for chunk in chain.astream(
            question,
            config={"callbacks": [langfuse_handler]},
        ):
            await response_msg.stream_token(chunk)

        await response_msg.update()