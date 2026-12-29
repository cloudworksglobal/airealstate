import sqlite3
import importlib
from contextlib import nullcontext
from typing import Annotated, TypedDict

try:
    st = importlib.import_module("streamlit")
except ModuleNotFoundError:
    class _FallbackStreamlit:
        class _ChatMessage:
            def __init__(self, *args, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc_value, traceback):
                return False

        def __init__(self):
            self.session_state = {}

        def set_page_config(self, *args, **kwargs):
            return None

        def title(self, *args, **kwargs):
            return None

        def caption(self, *args, **kwargs):
            return None

        def chat_message(self, *args, **kwargs):
            return self._ChatMessage()

        def chat_input(self, *args, **kwargs):
            return None

        def write(self, *args, **kwargs):
            return None

    st = _FallbackStreamlit()

from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage, BaseMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.sqlite import SqliteSaver

# ------------------------------------------------------------------
# 1. HERRAMIENTAS DEL AGENTE (Consultas a CatÃ¡logo)
# ------------------------------------------------------------------

@tool
def buscar_propiedades(zona: str, presupuesto_max: int) -> str:
    """Consulta el inventario inmobiliario segÃºn zona y presupuesto mÃ¡ximo."""
    inventario = [
        {"id": 101, "titulo": "Dpto 2 amb muy luminoso", "zona": "Palermo", "precio": 110000, "ambientes": 2},
        {"id": 102, "titulo": "Casa con patio y cochera", "zona": "Belgrano", "precio": 240000, "ambientes": 4},
        {"id": 103, "titulo": "Monoambiente moderno centro", "zona": "Palermo", "precio": 85000, "ambientes": 1},
        {"id": 104, "titulo": "Departamento 3 amb apto profesional", "zona": "Caballito", "precio": 130000, "ambientes": 3},
    ]
    
    resultados = [
        p for p in inventario 
        if p["zona"].lower() in zona.lower() and p["precio"] <= presupuesto_max
    ]
    
    if not resultados:
        return "No hay propiedades que coincidan con esos criterios exactos en el catÃ¡logo."
    
    return f"Inmuebles encontrados: {resultados}"

tools = [buscar_propiedades]

# ------------------------------------------------------------------
# 2. MODELO Y GRAFO DE LANGGRAPH
# ------------------------------------------------------------------

llm = ChatOllama(model="llama3.2", temperature=0.1)
llm_with_tools = llm.bind_tools(tools)

class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

def chatbot_node(state: AgentState):
    system_prompt = SystemMessage(
        content=(
            "Sos un Agente Inmobiliario virtual para el sitio web de la empresa. "
            "AtendÃ© al usuario con amabilidad. Cuando tengas datos suficientes (zona y presupuesto), "
            "ejecutÃ¡ la herramienta 'buscar_propiedades' para mostrarle opciones del catÃ¡logo real. "
            "MantenÃ© tus respuestas breves y directas."
        )
    )
    messages = [system_prompt] + state["messages"]
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}

# Construir el grafo
workflow = StateGraph(AgentState)
workflow.add_node("chatbot", chatbot_node)
workflow.add_node("tools", ToolNode(tools))

workflow.add_edge(START, "chatbot")
workflow.add_conditional_edges("chatbot", tools_condition)
workflow.add_edge("tools", "chatbot")

# Configurar Persistencia SQLite
conn = sqlite3.connect((("/tmp/agente_memoria.db") if __import__("os").getenv("VERCEL") else "agente_memoria.db"), check_same_thread=False)
memory = SqliteSaver(conn)

# Compilar App con Checkpointer de Memoria
app = workflow.compile(checkpointer=memory)

# ------------------------------------------------------------------
# 3. INTERFAZ WEB / WIDGET EN STREAMLIT
# ------------------------------------------------------------------

st.set_page_config(page_title="Widget Inmobiliario IA", page_icon="ðŸ¢")

st.title("ðŸ¢ Asistente Inmobiliario Inteligente")
st.caption("Agente local impulsado por LangGraph, Ollama y SQLite")

# Identificador de SesiÃ³n (Thread ID) para la memoria por cliente
if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = "cliente_session_1"

config = {"configurable": {"thread_id": st.session_state["thread_id"]}}

# Recuperar historial previo desde SQLite si existe
state_snapshot = app.get_state(config)
if state_snapshot.values and "messages" in state_snapshot.values:
    messages = state_snapshot.values["messages"]
else:
    messages = []

# Renderizar el historial de conversaciÃ³n en pantalla
for msg in messages:
    if isinstance(msg, HumanMessage):
        with st.chat_message("user"):
            st.write(msg.content)
    elif hasattr(msg, "content") and msg.content:
        # Evitar renderizar mensajes de llamadas internas a tools sin texto visible
        with st.chat_message("assistant"):
            st.write(msg.content)

# Input del Chat
if prompt := st.chat_input("Escribe tu consulta (ej: Busco dpto en Palermo hasta 120000 USD)..."):
    # Mostrar mensaje del usuario inmediatamente
    with st.chat_message("user"):
        st.write(prompt)

    # InvocaciÃ³n del agente
    input_message = HumanMessage(content=prompt)
    output = app.invoke({"messages": [input_message]}, config=config)

    # Mostrar respuesta del agente
    respuesta = output["messages"][-1].content
    with st.chat_message("assistant"):
        st.write(respuesta)