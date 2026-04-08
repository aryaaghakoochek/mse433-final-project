import os

from dotenv import load_dotenv
from langchain_community.chat_models import ChatOllama
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()


llm = ChatOllama(
    model=os.getenv("OLLAMA_MODEL", "qwen3:8b"),
    base_url=os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434"),
    temperature=float(os.getenv("OLLAMA_TEMPERATURE", "0")),
    timeout=int(os.getenv("OLLAMA_TIMEOUT", "12")),
    num_predict=int(os.getenv("OLLAMA_NUM_PREDICT", "80")),
)


def run_prompt(system_prompt: str, human_prompt: str) -> str:
    """Invoke the local Ollama model through a LangChain prompt chain."""
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            ("human", "{input}"),
        ]
    )
    chain = prompt | llm
    response = chain.invoke({"input": human_prompt})
    return (getattr(response, "content", None) or str(response)).strip()


def run_json_prompt(system_prompt: str, human_prompt: str) -> str:
    """Invoke Ollama through LangChain while requesting JSON output."""
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            ("human", "{input}"),
        ]
    )
    chain = prompt | llm.bind(format="json")
    response = chain.invoke({"input": human_prompt})
    return (getattr(response, "content", None) or str(response)).strip()
