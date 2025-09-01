from sentence_transformers import SentenceTransformer
import numpy as np

# Modelo de embeddings
embedder = SentenceTransformer("all-MiniLM-L6-v2")

# descrições de cada agente
AGENT_DESCRIPTIONS = {
    "massas": "Receitas de massas como macarrão, espaguete, lasanha, nhoque e risoto.",
    "carnes": "Receitas de carnes como bife, frango, churrasco e carne de panela.",
    "sobremesas": "Receitas de sobremesas como bolos, pudins, mousses e doces.",
    "saladas": "Receitas de saladas como alface, tomate, grão-de-bico e vegetais.",
}

AGENT_EMBEDS = {name: embedder.encode(desc) for name, desc in AGENT_DESCRIPTIONS.items()}


def route_question(question: str, agents: dict, threshold: float = 0.4, top_k: int = 2):
    """
    Envia a pergunta para até top_k agentes mais relevantes.
    Se nenhum agente passar do threshold, recusa.
    """
    q_emb = embedder.encode(question)

    # calcula similaridade coseno
    scores = {
        name: float(np.dot(q_emb, emb) / (np.linalg.norm(q_emb) * np.linalg.norm(emb)))
        for name, emb in AGENT_EMBEDS.items()
    }

    # ordena pelos scores
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)

    # seleciona top_k agentes com score acima do threshold
    selected = [(name, score) for name, score in ranked[:top_k] if score >= threshold]

    if not selected:
        return {"answer": "Desculpe, não encontrei nenhum agente relevante para essa pergunta."}

    # invoca múltiplos agentes
    combined_answers = []
    for agent_name, score in selected:
        ans = agents[agent_name].invoke({"input": question})
        if isinstance(ans, dict) and "answer" in ans:
            combined_answers.append(f"🍴 [{agent_name.upper()}]\n{ans['answer']}")

        if len(combined_answers) > 1:
            final = (
                "Aqui está uma receita combinada em tópicos, usando apenas informações culinárias:\n\n"
                + "\n\n".join(combined_answers)
            )

            return {"answer": final}

    # agente integrador: junta as respostas
    final = "Aqui está uma receita combinada baseada em vários especialistas:\n\n"
    final += "\n\n".join(combined_answers)
    return {"answer": final}
