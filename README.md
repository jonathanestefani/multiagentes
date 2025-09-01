# 🍳 Multi-Agentes de Receitas Culinárias com RAG

Este projeto implementa um sistema de **agentes autônomos** especializados em **receitas culinárias**, utilizando **LangChain + ChromaDB + Ollama**.  
Cada agente é responsável por um domínio específico:

- 🍝 **Massas**  
- 🥩 **Carnes**  
- 🍰 **Sobremesas**  
- 🥗 **Saladas**

O sistema permite consultas inteligentes e também combina informações entre agentes para montar receitas híbridas (ex.: *“macarrão com carne moída”*).

## 🚀 Tecnologias Utilizadas

- [Python 3.11+](https://www.python.org/)  
- [LangChain](https://www.langchain.com/)  
- [ChromaDB](https://www.trychroma.com/) – banco vetorial para RAG  
- [Sentence-Transformers](https://www.sbert.net/) – geração de embeddings  
- [Ollama](https://ollama.com/) – execução local de LLMs open source  
  - Modelos recomendados:
    - `llama3.1:8b`
    - `mixtral:8x7b` (mais avançado)
    - `llama3.1:70b`
    - `command-r` (especializado em RAG)

## 📂 Estrutura do Projeto
```bash
multi_agents_recipes/
│── data/ # base de dados de receitas
│ ├── massas.txt
│ ├── carnes.txt
│ ├── sobremesas.txt
│ └── saladas.txt
│
│── agents/ # agentes e supervisor
│ ├── rag_agent.py
│ ├── supervisor.py
│ └── llm.py
│
│── chroma_db/ # persistência dos embeddings
│── main.py # ponto de entrada
│── requirements.txt
│── README.md
```

## ⚙️ Instalação

### 1. Clone o repositório
```bash
git clone https://github.com/seu-usuario/multi_agents_recipes.git
cd multi_agents_recipes
```

### 2. Crie e ative o ambiente virtual
```bash
python3 -m venv .venv
source .venv/bin/activate
```
### 3. Instale as dependências
```bash
pip install -r requirements.txt
```
### 4. Instale e rode o Ollama
```bash
brew install ollama
ollama serve &
```
### Baixe um modelo (ex.: Llama 3.1 8B):
```bash
ollama pull llama3.1:8b
```
### ▶️ Execução
```bash
python main.py
```
### Exemplo de interação:
```bash
❓ Pergunta: como fazer macarrão com carne moída?
🤖 Resposta:
- Ingredientes:
  - macarrão espaguete
  - carne moída
  - molho de tomate
  - cebola, alho, azeite, sal, pimenta

- Modo de preparo:
  1. Cozinhe o macarrão em água com sal até ficar al dente.
  2. Refogue cebola e alho no azeite.
  3. Acrescente a carne moída e cozinhe até dourar.
  4. Adicione o molho de tomate e tempere.
  5. Sirva o molho de carne sobre o macarrão.
```
### 🧠 Funcionamento Interno
```bash
    RAG (Retrieval-Augmented Generation)
    As receitas em .txt são quebradas em chunks.
    Indexadas no ChromaDB com embeddings (all-MiniLM-L6-v2).
    Na pergunta, recupera-se o contexto mais próximo e passa ao modelo.
    Agentes Especialistas
    Cada agente consulta apenas sua coleção (Massas, Carnes, Saladas, Sobremesas).
    Isso garante foco no domínio e evita respostas fora do contexto.
    Supervisor Inteligente
    Calcula embeddings da pergunta.
    Decide qual agente (ou mais de um) deve responder.
    Pode integrar respostas de múltiplos agentes em uma única receita híbrida.
```