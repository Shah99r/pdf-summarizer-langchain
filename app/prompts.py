from app.langfuse import langfuse
from langchain_core.prompts import ChatPromptTemplate

# ── Intent detection ───────────────────────────────────────────────────────────

def get_intent_prompt():
    prompt = langfuse.get_prompt("intent_prompt")
    template_string = prompt.get_langchain_prompt()
    return ChatPromptTemplate.from_template(template_string)
    
# ── Prompts & chain ────────────────────────────────────────────────────────────

def get_summary_prompt():
    prompt = langfuse.get_prompt("summary_prompt")
    template_string = prompt.get_langchain_prompt()
    return ChatPromptTemplate.from_template(template_string)

def get_qa_prompt():
    prompt = langfuse.get_prompt("qa_prompt")
    template_string = prompt.get_langchain_prompt()
    return ChatPromptTemplate.from_template(template_string)