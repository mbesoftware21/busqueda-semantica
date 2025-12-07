# agent_graph_db.py

import os
import asyncio
from typing import TypedDict, Annotated, List, Optional
from operator import add
from dotenv import load_dotenv

# Dependencias DB
import asyncpg
from sentence_transformers import SentenceTransformer

# LangGraph
from langgraph.graph import StateGraph, START, END

# OpenAI
from openai import OpenAI

# Cargar .env
load_dotenv()

OPENAI_API_KEY = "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"
client = OpenAI(api_key=OPENAI_API_KEY)

# ---------------- I. CONFIGURACIÓN DEL VECTORIZADOR ----------------

EMBEDDING_MODEL = 'all-MiniLM-L6-v2'
vectorizer: Optional[SentenceTransformer] = None

DATABASE_URL = "postgresql://neondb_owner:npg_XIywpA97uQBP@ep-winter-waterfall-aenrws1g-pooler.c-2.us-east-2.aws.neon.tech/neondb?sslmode=require"

def initialize_vectorizer():
    global vectorizer
    if vectorizer is None:
        print(f"⏳ Cargando vectorizador Python: {EMBEDDING_MODEL}...")
        vectorizer = SentenceTransformer(EMBEDDING_MODEL)
        print("✅ Vectorizador cargado.")

def get_vector(text: str) -> List[float]:
    if vectorizer is None:
        initialize_vectorizer()
    return vectorizer.encode(text, convert_to_numpy=True).tolist()

# ---------------- II. BÚSQUEDA SEMÁNTICA ----------------

async def semantic_search(query: str, patient_dni: str) -> str:
    conn: Optional[asyncpg.Connection] = None

    try:
        QUERY = """
            SELECT 
                p.nombre,
                p.apellido,
                p.cedula,
                p.historial_enriquecido_txt,
                (p.paciente_vector <-> $2::vector) AS score
            FROM paciente p
            WHERE p.cedula = $1
            LIMIT 1;
        """

        query_vector = get_vector(query)
        pgvector_format = str(query_vector)

        conn = await asyncpg.connect(DATABASE_URL)
        result = await conn.fetchrow(QUERY, patient_dni, pgvector_format)

        if result:
            return f"""
                [CONTEXTO PACIENTE]
                Paciente: {result['nombre']} {result['apellido']} (Cédula/DNI: {result['cedula']})
                Relevancia: {result['score']:.4f}

                🧾 HISTORIAL COMPLETO:
                {result['historial_enriquecido_txt']}
            """

        return f"No se encontró historial para el paciente con Cédula/DNI {patient_dni}."

    except Exception as e:
        return f"[ERROR DB]: {e}"

    finally:
        if conn:
            await conn.close()

# ---------------- III. ESTADO + NODOS ----------------

class AgentState(TypedDict):
    query: str
    patient_dni: str
    dbContext: Annotated[str, add]
    diagnosis: Annotated[str, add]

async def retrieve_context_node(state: AgentState) -> AgentState:
    print(f"\n[NODO DB] Buscando historial clínico...")
    context = await semantic_search(state["query"], state["patient_dni"])
    return {"dbContext": context}

async def diagnosis_node(state: AgentState) -> AgentState:
    """Genera diagnóstico llamando a ChatGPT."""
    print("\n[NODO GPT] Generando diagnóstico...")

    prompt = f"""
Eres un médico experto.
Analiza el siguiente historial clínico del paciente y la pregunta del usuario.
Devuelve:

1. Riesgo actual
2. Posible diagnóstico (no definitivo)
3. Señales de alarma
4. Recomendaciones basadas en guías médicas

--- HISTORIAL ---
{state['dbContext']}

--- PREGUNTA ---
{state['query']}
"""

    response = client.chat.completions.create(
        model="gpt-4.1",
        messages=[{"role": "user", "content": prompt}]
    )

    diagnosis_text = response.choices[0].message.content

    return {"diagnosis": diagnosis_text}

# ---------------- IV. GRAFICA ----------------

def setup_graph():
    initialize_vectorizer()

    graph = StateGraph(AgentState)
    
    graph.add_node("retrieve_context", retrieve_context_node)
    graph.add_node("diagnosis_node", diagnosis_node)

    graph.add_edge(START, "retrieve_context")
    graph.add_edge("retrieve_context", "diagnosis_node")
    graph.add_edge("diagnosis_node", END)

    return graph.compile()

# ---------------- V. MAIN ----------------

async def main():
    TEST_PATIENT_DNI = 1023955260
    TEST_QUERY = "¿Qué riesgo hay por sus problemas respiratorios recientes?"

    print("\n--- AGENTE MÉDICO 🔥 ---")
    compiled = setup_graph()

    initial_state: AgentState = {
        "query": TEST_QUERY,
        "patient_dni": TEST_PATIENT_DNI,
        "dbContext": "",
        "diagnosis": "",
    }

    final = await compiled.ainvoke(initial_state)

    print("\n\n===== RESULTADO FINAL =====")
    print("📌 CONTEXTO DE BD:")
    print(final["dbContext"])
    print("\n🩺 DIAGNÓSTICO:")
    print(final["diagnosis"])
    print("===========================")

if __name__ == "__main__":
    asyncio.run(main())
