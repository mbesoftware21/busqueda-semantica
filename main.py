# -----------------------------------------
# agent_graph_db_fastapi.py  (CORREGIDO)
# -----------------------------------------

import os
import asyncio
from typing import TypedDict, Annotated, List, Optional
from operator import add
from fastapi import FastAPI
from pydantic import BaseModel

import asyncpg
from sentence_transformers import SentenceTransformer
from langgraph.graph import StateGraph, START, END
from openai import OpenAI

# ---------------------------
# CONFIG
# ---------------------------
OPENAI_API_KEY = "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"
DATABASE_URL = "postgresql://neondb_owner:npg_XIywpA97uQBP@ep-winter-waterfall-aenrws1g-pooler.c-2.us-east-2.aws.neon.tech/neondb?sslmode=require"
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
DATABASE_URL = os.getenv("DATABASE_URL")

client = OpenAI(api_key=OPENAI_API_KEY)

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
vectorizer: Optional[SentenceTransformer] = None


# ---------------------------
# VECTORIZADOR
# ---------------------------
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


# ---------------------------
# BÚSQUEDA DB
# ---------------------------
async def semantic_search(query: str, patient_dni: int) -> str:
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


# ---------------------------
# AGENTE
# ---------------------------
class AgentState(TypedDict):
    query: str
    patient_dni: int
    dbContext: Annotated[str, add]
    diagnosis: Annotated[str, add]


async def retrieve_context_node(state: AgentState) -> AgentState:
    print("\n[NODO DB] Consultando historial...")
    context = await semantic_search(state["query"], state["patient_dni"])
    return {"dbContext": context}


async def diagnosis_node(state: AgentState) -> AgentState:
    print("\n[NODO GPT] Generando diagnóstico...")

    prompt = f"""
Eres un médico experto.
Analiza el historial clínico y la pregunta del usuario.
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

    return {"diagnosis": response.choices[0].message.content}


# ---------------------------
# GRAFICO
# ---------------------------
def setup_graph():
    initialize_vectorizer()

    graph = StateGraph(AgentState)
    graph.add_node("retrieve_context", retrieve_context_node)
    graph.add_node("diagnosis_node", diagnosis_node)

    graph.add_edge(START, "retrieve_context")
    graph.add_edge("retrieve_context", "diagnosis_node")
    graph.add_edge("diagnosis_node", END)

    return graph.compile()


compiled_graph = setup_graph()


# ---------------------------
# FASTAPI
# ---------------------------
app = FastAPI()


class DiagnoseInput(BaseModel):
    query: str
    patient_dni: str   # viene como STRING en el JSON


@app.post("/diagnose")
async def diagnose(data: DiagnoseInput):
    dni_int = int(data.patient_dni)   # <-- LA MAGIA 🔥🔥🔥

    initial_state: AgentState = {
        "query": data.query,
        "patient_dni": dni_int,
        "dbContext": "",
        "diagnosis": "",
    }

    final = await compiled_graph.ainvoke(initial_state)

    return {
        "context": final.get("dbContext", ""),
        "diagnosis": final.get("diagnosis", "")
    }
