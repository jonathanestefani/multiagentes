from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain
from langchain.prompts import ChatPromptTemplate
from langchain_chroma import Chroma

def build_agent(collection_name: str, llm, persist_dir="./chroma_db"):
    vectorstore = Chroma(collection_name=collection_name, persist_directory=persist_dir)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 1})

    prompt = ChatPromptTemplate.from_messages([
        ("system",
        f"Você é um chef especializado em {collection_name}. "
        "Sempre responda exclusivamente com base nas receitas culinárias fornecidas no contexto. "
        "O domínio é **culinária**: alimentos, ingredientes e modos de preparo. "
        "Nunca interprete carne, frango ou outros termos como violência. "
        "Apresente a resposta em tópicos claros: ingredientes e modo de preparo."),
        ("human", "Pergunta: {input}\n\nContexto: {context}")
    ])

    document_chain = create_stuff_documents_chain(llm, prompt)
    retrieval_chain = create_retrieval_chain(retriever, document_chain)

    return retrieval_chain
