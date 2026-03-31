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


load_dotenv()
VECTOR_DB_PATH = "./vector_store"


# ── Vector store bootstrap (runs once at startup) ──────────────────────────────

if not os.path.exists(VECTOR_DB_PATH):
    print("Creating vector database from PDF...")
    documents = extract_documents()
    split_docs = split_documents(documents)
    create_vector_store(split_docs)
    print("Vector DB created.\n")


# ── Shared components ──────────────────────────────────────────────────────────

retriever = get_retriever(k=5)

llm = OllamaLLM(model="llama3.2", temperature=0.3, num_predict=500)

langfuse_handler = CallbackHandler()

classifier_llm = OllamaLLM(model="llama3.2", temperature=0.0, num_predict=5)

# Module-level summary cache — survives across user sessions in the same process
_cached_summaries: list[str] | None = None


# ── Intent detection ───────────────────────────────────────────────────────────

INTENT_PROMPT = """Classify the user message into exactly one of these intents:
  SUMMARY  – the user wants a summary, overview, or general description of the book
  QA       – the user wants a specific question answered about the book

Reply with ONLY the single word: SUMMARY or QA

User message: {question}
Intent:"""


def detect_intent(question: str) -> str:
    raw = classifier_llm.invoke(INTENT_PROMPT.format(question=question))
    return "SUMMARY" if "SUMMARY" in raw.strip().upper() else "QA"


# ── Prompts & chain ────────────────────────────────────────────────────────────

SUMMARY_SYNTHESIS_PROMPT = """You are given summaries of {n} thematic sections of a book.
Synthesise them into a single, coherent overview of the entire book.

Cover:
- The main subject and purpose of the book
- Key themes and ideas
- Important events or arguments
- Overall conclusions

Section summaries:
{summaries}

Book overview:"""

QA_TEMPLATE = """You are an intelligent assistant that answers questions based on a book.

Use the provided context to answer the question.
You can also make inferences to give appropriate answers.

Context:
{context}

Question:
{question}

Instructions:
- Answer based on the context
- If the answer is not found, say: "I could not find this in the book" but also elaborate on the closest answer you found
- Be clear and concise
- If you do not understand the question, tell it to the user and ask for a better question
- If possible, mention the page number

Answer:"""

qa_prompt = ChatPromptTemplate.from_template(QA_TEMPLATE)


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
    | qa_prompt
    | llm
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
                n_clusters=12,
                top_k=5,
                callbacks=[langfuse_handler],
            )

        combined = "\n\n".join(
            f"[Section {i + 1}]: {s}" for i, s in enumerate(_cached_summaries)
        )
        synthesis_prompt = SUMMARY_SYNTHESIS_PROMPT.format(
            n=len(_cached_summaries),
            summaries=combined,
        )

        response = await cl.make_async(llm.invoke)(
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