from langfuse import Langfuse
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate


load_dotenv()
langfuse = Langfuse()
INTENT_PROMPT = langfuse.get_prompt("intent_prompt")
# 1. Convert the Langfuse prompt layout to LangChain layout
# This translates the text to use `{question}` instead of `{{question}}`
langchain_template_string = INTENT_PROMPT.get_langchain_prompt()

# 2. Initialize your template with tracking metadata
langchain_prompt = ChatPromptTemplate.from_template(
    langchain_template_string,
    # metadata={"langfuse_prompt": INTENT_PROMPT} # Links telemetry data to Langfuse
)

# 3. Insert the value when executing or printing
print(langchain_prompt.format(question="this is a question"))
