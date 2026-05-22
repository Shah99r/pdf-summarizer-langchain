from dotenv import load_dotenv
load_dotenv()

import chainlit as cl
from app.data_ingestor import ingestor
from app.query_expander import query_expander
from app.rag_pipeline import rag_pipeline
from app.summarizer import summarizer
from app.langfuse import langfuse_handler
from app.prompts import get_summary_prompt
from app.models import ai_models, SUMMARY_RESPONSE_LLM


# ── Vector store bootstrap (runs once at startup) ──────────────────────────────
ingestor.initialize_vector_db()

# Module-level summary cache — survives across user sessions in the same process
_cached_summaries: list[str] | None = None

rag_chain = rag_pipeline.get_rag_chain()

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
    intent = query_expander.detect_intent(question)

    # Show a typing indicator while we work
    async with cl.Step(name=f"Intent → {intent}", show_input=False) as step:
        step.output = f"Detected intent: **{intent}**"

    if intent == "SUMMARY":
        # Summary can take a while — show a persistent status message
        status_msg = cl.Message(content="⏳ Generating book summary, please wait...")
        await status_msg.send()

        if _cached_summaries is None:
            _cached_summaries = await cl.make_async(summarizer.generate_cluster_summaries)(
                n_clusters=5,
                top_k=3,
                callbacks=[langfuse_handler],
            )

        combined = "\n\n".join(
            f"[Section {i + 1}]: {s}" for i, s in enumerate(_cached_summaries)
        )

        SUMMARY_PROMPT = get_summary_prompt()
        synthesis_prompt = SUMMARY_PROMPT.format(
            n=len(_cached_summaries),
            summaries=combined,
        )

        response = await cl.make_async(ai_models[SUMMARY_RESPONSE_LLM].invoke)(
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