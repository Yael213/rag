"""
ingest.py — Pipeline de ingesta del corpus para el Tutor Analítico RAG
=======================================================================
Este script:
  1. Carga todos los archivos .txt del directorio corpus/
  2. Divide cada documento en chunks con overlap
  3. Genera embeddings usando sentence-transformers (multilingüe)
  4. Guarda todo en ChromaDB de forma persistente

Uso:
    python ingest.py

Requisitos:
    pip install chromadb sentence-transformers
"""

import os
import json
import time
import chromadb
from chromadb.utils import embedding_functions

# -----------------------------------------------------------------------
# CONFIGURACIÓN — ajusta estas rutas si es necesario
# -----------------------------------------------------------------------

CORPUS_DIR   = "./corpus"          # Carpeta con los .txt del corpus
DB_DIR       = "./vector_store"    # Carpeta donde ChromaDB guardará los datos
COLLECTION   = "tutor_seguridad"   # Nombre de la colección en ChromaDB

# Parámetros de chunking
CHUNK_SIZE    = 500   # Caracteres por chunk
CHUNK_OVERLAP = 100   # Caracteres de solapamiento entre chunks consecutivos

# Modelo de embeddings — multilingüe, funciona bien en español, corre en CPU/GPU
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"

# -----------------------------------------------------------------------
# FUNCIONES
# -----------------------------------------------------------------------

def cargar_documentos(directorio: str) -> list[dict]:
    """
    Lee todos los archivos .txt del directorio y retorna una lista de dicts:
    [{"nombre": "doc1.txt", "texto": "contenido completo..."}, ...]
    """
    documentos = []
    archivos = sorted([f for f in os.listdir(directorio) if f.endswith(".txt")])

    if not archivos:
        print(f"[!] No se encontraron archivos .txt en '{directorio}'")
        return documentos

    for nombre in archivos:
        ruta = os.path.join(directorio, nombre)
        with open(ruta, "r", encoding="utf-8") as f:
            texto = f.read().strip()
        documentos.append({"nombre": nombre, "texto": texto})
        print(f"[+] Cargado: {nombre} ({len(texto):,} caracteres)")

    return documentos


def dividir_en_chunks(texto: str, chunk_size: int, overlap: int) -> list[str]:
    """
    Divide un texto en chunks de tamaño fijo con overlap.
    Intenta respetar saltos de línea para no cortar frases a la mitad.
    """
    chunks = []
    inicio = 0
    texto_len = len(texto)

    while inicio < texto_len:
        fin = inicio + chunk_size

        # Si no estamos al final, buscar el último salto de línea dentro del chunk
        # para no cortar palabras o frases a la mitad
        if fin < texto_len:
            ultimo_salto = texto.rfind("\n", inicio, fin)
            if ultimo_salto > inicio + (chunk_size // 2):
                fin = ultimo_salto

        chunk = texto[inicio:fin].strip()
        if chunk:
            chunks.append(chunk)

        inicio = fin - overlap  # Retroceder 'overlap' caracteres para solapamiento

    return chunks


def preparar_chunks(documentos: list[dict]) -> tuple[list, list, list]:
    """
    Procesa todos los documentos y retorna:
    - ids:       IDs únicos para ChromaDB  ["doc1_chunk_0", "doc1_chunk_1", ...]
    - textos:    El contenido de cada chunk
    - metadatos: Info del documento origen  [{"fuente": "doc1.txt", "chunk": 0}, ...]
    """
    ids       = []
    textos    = []
    metadatos = []

    for doc in documentos:
        nombre_base = os.path.splitext(doc["nombre"])[0]  # Quitar .txt
        chunks = dividir_en_chunks(doc["texto"], CHUNK_SIZE, CHUNK_OVERLAP)

        print(f"    → {doc['nombre']}: {len(chunks)} chunks generados")

        for i, chunk in enumerate(chunks):
            ids.append(f"{nombre_base}_chunk_{i}")
            textos.append(chunk)
            metadatos.append({
                "fuente": doc["nombre"],
                "chunk_index": i,
                "chunk_total": len(chunks),
            })

    return ids, textos, metadatos


def guardar_en_chromadb(ids, textos, metadatos):
    """
    Inicializa ChromaDB, crea (o carga) la colección y guarda los chunks.
    Los embeddings se generan automáticamente con el modelo configurado.
    """
    print(f"\n[*] Iniciando ChromaDB en '{DB_DIR}'...")
    client = chromadb.PersistentClient(path=DB_DIR)

    # Función de embeddings usando sentence-transformers
    emb_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBEDDING_MODEL
    )

    # Eliminar colección previa si existe (para reingestas limpias)
    colecciones_existentes = [c.name for c in client.list_collections()]
    if COLLECTION in colecciones_existentes:
        print(f"[!] Colección '{COLLECTION}' ya existe. Eliminando para reingestar...")
        client.delete_collection(COLLECTION)

    coleccion = client.create_collection(
        name=COLLECTION,
        embedding_function=emb_fn,
        metadata={"hnsw:space": "cosine"}  # Similitud coseno para texto
    )

    # Guardar en lotes de 50 para no saturar memoria
    LOTE = 50
    total = len(ids)
    print(f"[*] Guardando {total} chunks en ChromaDB (lotes de {LOTE})...")

    for i in range(0, total, LOTE):
        coleccion.add(
            ids=ids[i:i+LOTE],
            documents=textos[i:i+LOTE],
            metadatas=metadatos[i:i+LOTE],
        )
        print(f"    → Lote {i//LOTE + 1}/{(total + LOTE - 1)//LOTE} guardado")

    return coleccion


def verificar_ingesta(coleccion):
    """
    Hace una consulta de prueba para verificar que el RAG funciona.
    """
    print("\n[*] Verificando con consulta de prueba...")
    resultado = coleccion.query(
        query_texts=["homicidios dolosos entidades federativas México"],
        n_results=3,
    )

    print("\n--- Top 3 chunks recuperados ---")
    for i, (doc, meta) in enumerate(zip(
        resultado["documents"][0],
        resultado["metadatas"][0]
    )):
        print(f"\n[{i+1}] Fuente: {meta['fuente']} | Chunk {meta['chunk_index']}")
        print(f"     Texto: {doc[:200]}...")
    print("--------------------------------")


def guardar_resumen(ids, metadatos):
    """
    Guarda un resumen JSON de la ingesta para referencia.
    """
    resumen = {
        "total_chunks": len(ids),
        "modelo_embeddings": EMBEDDING_MODEL,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "documentos": {}
    }
    for meta in metadatos:
        fuente = meta["fuente"]
        if fuente not in resumen["documentos"]:
            resumen["documentos"][fuente] = meta["chunk_total"]

    ruta = os.path.join(DB_DIR, "ingesta_resumen.json")
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(resumen, f, ensure_ascii=False, indent=2)
    print(f"\n[+] Resumen guardado en: {ruta}")


# -----------------------------------------------------------------------
# MAIN
# -----------------------------------------------------------------------

if __name__ == "__main__":
    inicio = time.time()

    print("=" * 60)
    print(" PIPELINE DE INGESTA — Tutor Analítico RAG")
    print("=" * 60)

    # 1. Cargar documentos
    print(f"\n[1/4] Cargando documentos desde '{CORPUS_DIR}'...")
    documentos = cargar_documentos(CORPUS_DIR)
    if not documentos:
        print("[ERROR] No hay documentos. Agrega archivos .txt a la carpeta corpus/")
        exit(1)

    # 2. Dividir en chunks
    print(f"\n[2/4] Dividiendo en chunks (tamaño={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})...")
    ids, textos, metadatos = preparar_chunks(documentos)
    print(f"\n    Total chunks generados: {len(ids)}")

    # 3. Guardar en ChromaDB
    print("\n[3/4] Generando embeddings y guardando en ChromaDB...")
    print(f"      Modelo: {EMBEDDING_MODEL}")
    print("      (Primera ejecución descarga el modelo ~420MB, espera un momento...)\n")
    coleccion = guardar_en_chromadb(ids, textos, metadatos)

    # 4. Verificar
    print("\n[4/4] Verificando ingesta...")
    verificar_ingesta(coleccion)

    # Resumen final
    guardar_resumen(ids, metadatos)

    duracion = time.time() - inicio
    print(f"\n{'='*60}")
    print(f" Ingesta completada en {duracion:.1f} segundos")
    print(f" Chunks totales: {len(ids)}")
    print(f" Vector store:   {DB_DIR}/")
    print(f"{'='*60}\n")