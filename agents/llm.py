from langchain_community.llms import Ollama

def get_llm(model_name: str = "llama3.1:8b"):
    return Ollama(model=model_name, temperature=0)
