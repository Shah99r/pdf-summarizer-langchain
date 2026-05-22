from app.prompts import get_intent_prompt
from app.models import ai_models, INTENT_LLM

class QueryExpander:
    def __init__(self):
        self.classifier_llm = ai_models[INTENT_LLM]
        self.intent_prompt = get_intent_prompt()

    def detect_intent(self, question: str) -> str:
        prompt = self.intent_prompt.format(question=question)
        raw = self.classifier_llm.invoke(prompt)
        if "SUMMARY" in raw.strip().upper():
            return "SUMMARY"
        else:
            return "QA"
