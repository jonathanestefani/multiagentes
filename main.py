import os
from sentence_transformers import SentenceTransformer
import chromadb
from agents.rag_agent import build_agent
from agents.supervisor import route_question
from agents.llm import get_llm
import os
os.environ["CHROMA_TELEMETRY_ENABLED"] = "false"

# ====== CONFIG ======
DATA_DIR = "./data"
PERSIST_DIR = "./chroma_db"
COLLECTIONS = {
    "massas": "massas.txt",
    "carnes": "carnes.txt",
    "sobremesas": "sobremesas.txt",
    "saladas": "saladas.txt"
}

# ====== CRIAR EMBEDDINGS ======
def build_collections():
    client = chromadb.PersistentClient(path=PERSIST_DIR)
    embedder = SentenceTransformer("all-MiniLM-L6-v2")

    for name, file in COLLECTIONS.items():
        try:
            client.delete_collection(name)
        except:
            pass
        coll = client.create_collection(name)

        with open(os.path.join(DATA_DIR, file), "r", encoding="utf-8") as f:
            text = f.read()

        chunks = [c.strip() for c in text.split("\n") if c.strip()]
        embeddings = embedder.encode(chunks, convert_to_numpy=True).tolist()

        ids = [f"{name}_{i}" for i in range(len(chunks))]
        coll.add(ids=ids, documents=chunks, embeddings=embeddings)
        print(f"✔ {len(chunks)} chunks adicionados à coleção {name}")

# ====== MAIN ======
if __name__ == "__main__":
    build_collections()

    llm = get_llm("llama3.1:70b")  # 👈 aqui usamos modelo open source no Ollama
    agents = {name: build_agent(name, llm, persist_dir=PERSIST_DIR) for name in COLLECTIONS}

    while True:
        q = input("\n❓ Pergunta: ")
        if q.lower() in ["sair", "exit", "quit"]:
            break
        ans = route_question(q, agents)
        if isinstance(ans, dict) and "answer" in ans:
            print("🤖 Resposta:\n", ans["answer"])
        else:
            print("🤖 Resposta:", ans)




