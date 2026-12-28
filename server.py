# -*- coding: utf-8 -*-
import os
import time
import re
import json
import requests
from fastapi import FastAPI, Request, Response, BackgroundTasks
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=False, allow_methods=["*"], allow_headers=["*"])

VERIFY_TOKEN = "mi_token_secreto_123"
PHONE_NUMBER_ID = "1334309566437960"
META_ACCESS_TOKEN = "EAAp5xOeI09IBSwkDtf6Mpcnu7yecIo6ooFmYm6QqgjnUrzXWZBhD5Y3eWuJe2F0R635dCHGJq7ld13ASMZBqOsDkF9TjzVrgWeQ3oCMaFLfQv250PqAtER2IRV5rXthaR6EIeZCb9lUbahokDmHyC0XllTfofAK7KpNt8WpkUFEpwmONbrSk83tE1EFcSx0AdG7je9mADofnyhaY5NdCWhfZAiMhTGrg3vZBmXmkNPqZCKt68cyWZCygWlBuKBKneZBvHdDokOBuozyf6I2mPoH1BaEoRaX8KD0ZD"

HISTORIAL_CHATS = {}

def cargar_propiedades():
    try:
        with open("propiedades.json", "r", encoding="utf-8") as f:
            data = json.load(f)
            for p in data:
                nums = re.findall(r'\d+', p.get("precio", "").replace(".", ""))
                p["precio_num"] = int(nums[0]) if nums else 0
            return data
    except Exception as e:
        print(f"[ERROR CARGANDO PROPIEDADES] {e}")
        return []

PROPIEDADES = cargar_propiedades()

def extraer_presupuesto(texto: str):
    texto_limpio = texto.lower().replace(".", "").replace(",", "")
    match_k = re.search(r'(\d+)\s*(?:mil|k)', texto_limpio)
    if match_k:
        return int(match_k.group(1)) * 1000
    match_num = re.search(r'(\d{5,7})', texto_limpio)
    if match_num:
        return int(match_num.group(1))
    return None

def buscar_propiedades_relevantes(consulta: str):
    consulta_lower = consulta.lower()
    presupuesto = extraer_presupuesto(consulta)
    candidatas = []

    for p in PROPIEDADES:
        puntos = 0
        texto_ficha = f"{p['titulo']} {p['tipo']} {p['zona']} {p['ubicacion']} {p['operacion']}".lower()
        palabras = [w for w in re.findall(r'\w+', consulta_lower) if len(w) > 3]
        for w in palabras:
            if w in texto_ficha:
                puntos += 2

        if presupuesto and p["precio_num"] > 0:
            if p["precio_num"] <= presupuesto:
                puntos += 4
            elif p["precio_num"] <= presupuesto * 1.15:
                puntos += 2

        if puntos > 0:
            candidatas.append((puntos, p))

    candidatas.sort(key=lambda x: x[0], reverse=True)
    if candidatas:
        return [item[1] for item in candidatas[:2]]
    return PROPIEDADES[:2]

OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")

TENANTS = {
    "maxipublica": {
        "brand": "Maxipública",
        "region": "Argentina",
        "office": "consultar sucursal asignada",
        "email": "contacto@maxipublica.com",
    },
    "altovalle": {
        "brand": "Alto Valle Prop",
        "region": "Río Negro y Neuquén",
        "office": "Rodhe 1080, General Roca",
        "email": "avalleprop@gmail.com",
    },
}

import os as _os

def _consultar_llm_externo(prompt_final: str, system_prompt: str):
    api_key = _os.getenv("FAST_LLM_API_KEY") or _os.getenv("GROQ_API_KEY") or _os.getenv("OPENAI_API_KEY")
    base_url = _os.getenv("FAST_LLM_URL", "https://api.groq.com/openai/v1/chat/completions")
    model = _os.getenv("FAST_LLM_MODEL", "llama-3.1-8b-instant")
    if not api_key:
        return None
    r = requests.post(
        base_url,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt_final},
            ],
            "max_tokens": 90,
            "temperature": 0.25,
        },
        timeout=4,
    )
    r.raise_for_status()
    data = r.json()
    return data["choices"][0]["message"]["content"].strip()

def consultar_ollama(cliente_id: str, prompt: str, tenant_key: str = "maxipublica") -> str:
    propiedades_contexto = buscar_propiedades_relevantes(prompt)
    fichas = ""
    for p in propiedades_contexto:
        fichas += f"- {p['titulo']}: Ubicado en {p['ubicacion']}. Superficie {p['metros']} m2 cubiertos, {p['dormitorios']} dorm. Valor: {p['precio']}.\n"

    historial = HISTORIAL_CHATS.get(cliente_id, [])[-3:]
    historial_str = ""
    for h in historial:
        historial_str += f"Cliente: {h['user']}\nAsesor: {h['bot']}\n"

    system_prompt = (
        "Sos el asesor de ventas oficial de Alto Valle Prop (inmobiliaria de Rio Negro y Neuquen). "
        "Tu mision es asesorar con calidez, profesionalismo y persuadir al cliente a coordinar una visita.\n"
        "DATOS DE LA INMOBILIARIA:\n"
        "- Oficina central: Rodhe 1080, General Roca.\n"
        "- Mail: avalleprop@gmail.com.\n\n"
        "PROPIEDADES RECOMENDADAS DE LA CARTERA:\n"
        f"{fichas}\n"
        "PAUTAS DE RESPUESTA:\n"
        "1. Usa tono argentino natural y profesional.\n"
        "2. Cita la propiedad recomendada con su valor en USD, ubicacion y metros exactos (nunca inventes datos).\n"
        "3. Maximo 2 o 3 oraciones contundentes.\n"
        "4. Cerra siempre con una pregunta para coordinar visita o enviar fotos por WhatsApp."
    )

    prompt_final = f"{system_prompt}\n\n{historial_str}Cliente: {prompt}\nAsesor:"

    try:
        try:
            ext_reply = _consultar_llm_externo(prompt_final, system_prompt)
            if ext_reply:
                return ext_reply
        except Exception as _ext_err:
            print(f"[FAST_LLM FALLBACK] {_ext_err}")

        try:
            ext_reply = _consultar_llm_externo(prompt_final, system_prompt)
            if ext_reply:
                return ext_reply
        except Exception as _ext_err:
            print(f"[FAST_LLM FALLBACK] {_ext_err}")

        r = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": OLLAMA_MODEL,
                "prompt": prompt_final,
                "stream": False,
                "options": {
                    "num_predict": 140,
                    "temperature": 0.25
                }
            },
            timeout=18
        )
        r.raise_for_status()
        data = r.json()
        respuesta = (data.get("response") or "").strip()
        if not respuesta and propiedades_contexto:
            p0 = propiedades_contexto[0]
            respuesta = (
                f"Para {t['brand']}, te sugiero {p0.get('titulo')} en {p0.get('ubicacion')} "
                f"({p0.get('metros')} m2, {p0.get('dormitorios')} dorm., {p0.get('precio')}). "
                f"¿Coordinamos una visita o te paso más detalles?"
            )
        elif not respuesta:
            respuesta = f"En {t['brand']} tenemos opciones disponibles. ¿Me confirmás zona o presupuesto?"

        if cliente_id not in HISTORIAL_CHATS:
            HISTORIAL_CHATS[cliente_id] = []
        HISTORIAL_CHATS[cliente_id].append({"user": prompt, "bot": respuesta})

        return respuesta
    except Exception as e:
        print(f"[OLLAMA ERROR] {e}")
        return "Disculpame, tuvimos un microcorte. Me reiteras tu consulta o presupuesto?"

def procesar_y_responder_whatsapp(cliente_id: str, mensaje: str):
    print(f"[OLLAMA] Mensaje de {cliente_id}: {mensaje}")
    respuesta_ia = consultar_ollama(cliente_id, mensaje)
    print(f"[OLLAMA] Respuesta: {respuesta_ia}")

    exito = enviar_mensaje_whatsapp(cliente_id, respuesta_ia)
    if not exito and cliente_id.startswith("549"):
        numero_alt = "54" + cliente_id[3:]
        enviar_mensaje_whatsapp(numero_alt, respuesta_ia)

@app.post("/webhook")
async def receive_whatsapp(request: Request, background_tasks: BackgroundTasks):
    data = await request.json()
    try:
        entry = data["entry"][0]["changes"][0]["value"]
        if "messages" in entry:
            mensaje = entry["messages"][0]["text"]["body"]
            cliente_id = entry["messages"][0]["from"]
            print(f"[INBOUND] WhatsApp de {cliente_id}: {mensaje}")
            background_tasks.add_task(procesar_y_responder_whatsapp, cliente_id, mensaje)
    except Exception as e:
        print(f"[ERROR] {e}")
    return {"status": "ok"}

@app.get("/webhook")
async def verify_webhook(request: Request):
    params = request.query_params
    if params.get("hub.mode") == "subscribe" and params.get("hub.verify_token") == VERIFY_TOKEN:
        return Response(content=params.get("hub.challenge"), status_code=200)
    return Response(content="Error", status_code=403)

def enviar_mensaje_whatsapp(to_number: str, text: str) -> bool:
    url = f"https://graph.facebook.com/v20.0/{PHONE_NUMBER_ID}/messages"
    headers = {
        "Authorization": f"Bearer {META_ACCESS_TOKEN}",
        "Content-Type": "application/json"
    }
    payload = {
        "messaging_product": "whatsapp",
        "to": to_number,
        "type": "text",
        "text": {"body": text}
    }
    r = requests.post(url, json=payload, headers=headers)
    if r.status_code == 200:
        print(f"[OUTBOUND] Enviado exitosamente a {to_number}")
        return True
    else:
        print(f"[ERROR META] Status {r.status_code}: {r.text}")
        return False


# === MAXIPUBLICA_DEMO_ENDPOINTS ===
class DemoChatRequest(BaseModel):
    message: str
    session_id: str = "maxipublica-demo"
    tenant_key: str = "maxipublica"
    fast: bool = False

@app.middleware("http")
async def add_timing_header(request: Request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Response-Time-Ms"] = f"{(time.perf_counter() - t0) * 1000:.1f}"
    return response

@app.get("/api/health")
def api_health():
    ollama_ok = False
    try:
        r = requests.get("http://localhost:11434/api/tags", timeout=2)
        ollama_ok = r.status_code == 200
    except Exception:
        ollama_ok = False
    return {
        "status": "ok",
        "model": OLLAMA_MODEL,
        "ollama_reachable": ollama_ok,
        "properties_loaded": len(PROPIEDADES),
        "active_sessions": len(HISTORIAL_CHATS),
        "tenants": list(TENANTS.keys()) if "TENANTS" in globals() else ["maxipublica"],
        "architecture": {
            "ui": "index.html",
            "api": "FastAPI (server.py)",
            "retrieval": "propiedades.json (scoring texto + presupuesto)",
            "memory": "HISTORIAL_CHATS (RAM) / agente_memoria.db",
            "llm": "Ollama local (http://localhost:11434)",
        },
    }

DEMO_CACHE = {}

def _format_rag_fast(brand: str, props: list) -> str:
    if not props:
        return f"En {brand} tenemos opciones disponibles. ¿Qué zona o presupuesto buscás?"
    p0 = props[0]
    return (
        f"En {brand} te recomiendo {p0.get('titulo')} en {p0.get('ubicacion')} "
        f"({p0.get('metros')} m2, {p0.get('dormitorios')} dorm., {p0.get('precio')}). "
        f"¿Coordinamos una visita o te envío fotos por WhatsApp?"
    )

@app.post("/api/demo/chat")
def api_demo_chat(req: DemoChatRequest):
    t0 = time.perf_counter()
    t_ret = time.perf_counter()
    candidatas = buscar_propiedades_relevantes(req.message)
    retrieval_ms = (time.perf_counter() - t_ret) * 1000

    cache_key = f"{req.tenant_key}::{' '.join(req.message.lower().split())}"
    t_llm = time.perf_counter()
    cached = False
    if req.fast:
        brand = TENANTS.get(req.tenant_key, TENANTS["maxipublica"])["brand"] if "TENANTS" in globals() else "Maxipública"
        reply = _format_rag_fast(brand, candidatas)
    elif cache_key in DEMO_CACHE:
        reply = DEMO_CACHE[cache_key]
        cached = True
    else:
        try:
            reply = consultar_ollama(req.session_id, req.message, req.tenant_key)
        except TypeError:
            reply = consultar_ollama(req.session_id, req.message)
        DEMO_CACHE[cache_key] = reply
    llm_ms = (time.perf_counter() - t_llm) * 1000

    return {
        "reply": reply,
        "session_id": req.session_id,
        "tenant_key": req.tenant_key,
        "model": OLLAMA_MODEL,
        "timings_ms": {
            "retrieval": round(retrieval_ms, 1),
            "llm": round(llm_ms, 1),
            "total": round((time.perf_counter() - t0) * 1000, 1),
        },
        "retrieved_properties": [
            {
                "titulo": item.get("titulo"),
                "ubicacion": item.get("ubicacion"),
                "precio": item.get("precio"),
            }
            for item in candidatas
        ],
    }

# === SERVE_INDEX_DEMO ===
@app.get("/")
@app.get("/demo")
def serve_demo_ui():
    return FileResponse("index.html", media_type="text/html")
