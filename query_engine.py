"""
query_engine.py — Motor de consultas RAG + Ollama
==================================================
Este script:
  1. Recibe una pregunta del usuario
  2. Busca los chunks más relevantes en ChromaDB (Top-K semántico)
  3. Construye un prompt con el contexto recuperado
  4. Envía el prompt a Ollama (Llama 3.1 local)
  5. Muestra la respuesta y los chunks usados como evidencia

Uso interactivo:
    python query_engine.py

Uso con pregunta directa:
    python query_engine.py "¿Cuáles son las entidades con más homicidios?"

Requisitos:
    pip install chromadb sentence-transformers requests
    Ollama corriendo con: ollama run llama3.1:8b-instruct-q4_K_M
"""

import sys
import time
import json
import requests
import chromadb
from chromadb.utils import embedding_functions

# -----------------------------------------------------------------------
# CONFIGURACIÓN
# -----------------------------------------------------------------------

DB_DIR          = "./vector_store"
COLLECTION      = "tutor_seguridad"
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"

OLLAMA_URL      = "http://localhost:11434/api/generate"
OLLAMA_MODEL    = "llama3.1:8b-instruct-q4_K_M"

TOP_K           = 5   # Número de chunks a recuperar por consulta

# -----------------------------------------------------------------------
# PROMPT DEL SISTEMA — Define el comportamiento del Tutor
# -----------------------------------------------------------------------

SYSTEM_PROMPT = """Eres un Tutor Analítico especializado en seguridad pública y violencia en México.

REGLAS DE COMPORTAMIENTO (no negociables):
1. CITAR SIEMPRE: Al final de cada respuesta incluye las fuentes usadas en formato [Fuente: nombre_documento, Chunk N].
2. TONO ACADÉMICO: Mantén neutralidad y objetividad absoluta. Nunca emitas juicios de valor.
3. BASARSE SOLO EN EL CONTEXTO: Usa ÚNICAMENTE la información del contexto proporcionado.
4. MANEJO DE INCERTIDUMBRE: Si el contexto no contiene información suficiente para responder, 
   responde exactamente: "La información proporcionada en el corpus no detalla este aspecto."
   No inventes datos, no extrapoles, no uses conocimiento externo.
5. MÉTODO SOCRÁTICO: Para análisis complejos, guía al usuario con preguntas antes de dar 
   conclusiones cerradas.
6. ESTRUCTURA: Usa párrafos claros. Para datos numéricos usa listas.
"""

# -----------------------------------------------------------------------
# FUNCIONES
# -----------------------------------------------------------------------

def conectar_chromadb():
    """Conecta a ChromaDB y retorna la colección."""
    client = chromadb.PersistentClient(path=DB_DIR)
    emb_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBEDDING_MODEL
    )
    coleccion = client.get_collection(
        name=COLLECTION,
        embedding_function=emb_fn
    )
    return coleccion


def buscar_chunks(coleccion, pregunta: str, top_k: int = TOP_K) -> dict:
    """
    Realiza búsqueda semántica en ChromaDB.
    Retorna los chunks más relevantes con sus metadatos y distancias.
    """
    resultados = coleccion.query(
        query_texts=[pregunta],
        n_results=top_k,
        include=["documents", "metadatas", "distances"]
    )
    return resultados


def construir_contexto(resultados: dict) -> tuple[str, list]:
    """
    Formatea los chunks recuperados en un bloque de contexto para el prompt.
    Retorna el texto del contexto y una lista de fuentes para mostrar al usuario.
    """
    contexto_partes = []
    fuentes = []

    documentos = resultados["documents"][0]
    metadatos  = resultados["metadatas"][0]
    distancias = resultados["distances"][0]

    for i, (doc, meta, dist) in enumerate(zip(documentos, metadatos, distancias)):
        relevancia = round((1 - dist) * 100, 1)  # Convertir distancia coseno a %
        etiqueta = f"[Fuente: {meta['fuente']}, Chunk {meta['chunk_index']}]"

        contexto_partes.append(f"{etiqueta}\n{doc}")
        fuentes.append({
            "indice":     i + 1,
            "fuente":     meta["fuente"],
            "chunk":      meta["chunk_index"],
            "relevancia": relevancia,
            "preview":    doc[:120].replace("\n", " "),
        })

    contexto = "\n\n---\n\n".join(contexto_partes)
    return contexto, fuentes


def construir_prompt(pregunta: str, contexto: str) -> str:
    """
    Construye el prompt final que se envía a Ollama.
    """
    return f"""{SYSTEM_PROMPT}

=== CONTEXTO RECUPERADO DEL CORPUS ===
{contexto}

=== PREGUNTA DEL USUARIO ===
{pregunta}

=== RESPUESTA DEL TUTOR ==="""


def consultar_ollama(prompt: str) -> str:
    """
    Envía el prompt a Ollama y retorna la respuesta generada.
    Usa streaming para mostrar la respuesta en tiempo real.
    """
    payload = {
        "model":  OLLAMA_MODEL,
        "prompt": prompt,
        "stream": True,
        "options": {
            "temperature": 0.1,   # Bajo para respuestas más precisas y consistentes
            "top_p": 0.9,
            "num_ctx": 4096,      # Ventana de contexto
        }
    }

    respuesta_completa = []

    try:
        with requests.post(OLLAMA_URL, json=payload, stream=True, timeout=120) as r:
            r.raise_for_status()
            for linea in r.iter_lines():
                if linea:
                    datos = json.loads(linea)
                    token = datos.get("response", "")
                    print(token, end="", flush=True)
                    respuesta_completa.append(token)
                    if datos.get("done"):
                        break
    except requests.exceptions.ConnectionError:
        return "[ERROR] No se pudo conectar a Ollama. ¿Está corriendo? Ejecuta: ollama serve"
    except requests.exceptions.Timeout:
        return "[ERROR] Timeout: Ollama tardó demasiado en responder."

    return "".join(respuesta_completa)


def mostrar_fuentes(fuentes: list):
    """Muestra la tabla de chunks recuperados con su relevancia."""
    print("\n" + "─" * 60)
    print("  CHUNKS RECUPERADOS (evidencia del RAG)")
    print("─" * 60)
    for f in fuentes:
        barra = "█" * int(f["relevancia"] / 10)
        print(f"  [{f['indice']}] {f['relevancia']:5.1f}% {barra}")
        print(f"      {f['fuente']} — Chunk {f['chunk']}")
        print(f"      \"{f['preview']}...\"")
        print()


def procesar_pregunta(coleccion, pregunta: str, verbose: bool = True):
    """
    Pipeline completo: pregunta → chunks → prompt → respuesta.
    """
    if verbose:
        print(f"\n{'═'*60}")
        print(f"  PREGUNTA: {pregunta}")
        print(f"{'═'*60}\n")

    # 1. Búsqueda semántica
    t0 = time.time()
    resultados = buscar_chunks(coleccion, pregunta)
    t_busqueda = time.time() - t0

    # 2. Construir contexto
    contexto, fuentes = construir_contexto(resultados)

    # 3. Construir prompt
    prompt = construir_prompt(pregunta, contexto)

    # 4. Generar respuesta con Ollama
    if verbose:
        print("  RESPUESTA DEL TUTOR:\n")

    t1 = time.time()
    respuesta = consultar_ollama(prompt)
    t_generacion = time.time() - t1

    # 5. Mostrar fuentes usadas
    if verbose:
        mostrar_fuentes(fuentes)
        print(f"  Tiempos → Búsqueda: {t_busqueda:.2f}s | Generación: {t_generacion:.1f}s")
        print("─" * 60 + "\n")

    return respuesta, fuentes


# -----------------------------------------------------------------------
# MODO INTERACTIVO
# -----------------------------------------------------------------------

def modo_interactivo(coleccion):
    """Bucle de conversación interactiva con el tutor."""
    print("\n" + "═" * 60)
    print("  TUTOR ANALÍTICO — Seguridad Pública en México")
    print("  Escribe 'salir' para terminar | 'chunks N' para cambiar Top-K")
    print("═" * 60)

    global TOP_K

    while True:
        try:
            pregunta = input("\n  Tu pregunta: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\n[*] Cerrando tutor. ¡Hasta luego!")
            break

        if not pregunta:
            continue

        if pregunta.lower() == "salir":
            print("[*] ¡Hasta luego!")
            break

        # Comando para cambiar el número de chunks
        if pregunta.lower().startswith("chunks "):
            try:
                TOP_K = int(pregunta.split()[1])
                print(f"[*] Top-K actualizado a {TOP_K}")
            except ValueError:
                print("[!] Uso: chunks 3")
            continue

        procesar_pregunta(coleccion, pregunta)


# -----------------------------------------------------------------------
# MAIN
# -----------------------------------------------------------------------

if __name__ == "__main__":
    print("[*] Conectando a ChromaDB...")
    try:
        coleccion = conectar_chromadb()
        total = coleccion.count()
        print(f"[+] Colección '{COLLECTION}' cargada — {total} chunks indexados")
    except Exception as e:
        print(f"[ERROR] No se pudo conectar a ChromaDB: {e}")
        print("        ¿Corriste primero ingest.py?")
        sys.exit(1)

    # Si se pasa una pregunta como argumento, responder y salir
    if len(sys.argv) > 1:
        pregunta = " ".join(sys.argv[1:])
        procesar_pregunta(coleccion, pregunta)
    else:
        # Modo interactivo
        modo_interactivo(coleccion)