"""Compara FAISS (IndexFlatIP) con NumPy usando la caché del experimento 02."""

import time
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

RAIZ = Path(__file__).resolve().parent.parent
CATALOGO = RAIZ / "datos" / "catalogo_muestra.csv"
CACHE = RAIZ / ".cache" / "muestra_e5_small.npz"  # creada por 02_busqueda_exacta.py
MODELO = "intfloat/multilingual-e5-small"
CONSULTA = "zapatillas deportivas para correr"
TOP_K = 10
CALENTAMIENTO = 10
REPETICIONES = 100

# --- Datos: se reutiliza la caché, no se regeneran embeddings ---
if not CACHE.exists():
    raise SystemExit(f"Falta {CACHE.relative_to(RAIZ)}: ejecuta antes 02_busqueda_exacta.py")

catalogo = pd.read_csv(CATALOGO, dtype=str, keep_default_na=False)
with np.load(CACHE) as datos:
    embeddings = np.ascontiguousarray(datos["embeddings"], dtype=np.float32)
    record_ids = datos["record_ids"]

# La fila i de la matriz debe corresponder a la fila i del catálogo.
assert (record_ids == catalogo["record_id"].to_numpy(dtype=str)).all(), "caché desalineada"
print("Matriz:", embeddings.shape)

# --- Consulta: se codifica una sola vez, fuera de las latencias ---
modelo = SentenceTransformer(MODELO, device="cuda")
consulta = modelo.encode("query: " + CONSULTA, normalize_embeddings=True)
consulta = np.ascontiguousarray(consulta, dtype=np.float32)

# --- Construcción del índice FAISS (producto interno = coseno al ir normalizados) ---
inicio = time.perf_counter()
indice = faiss.IndexFlatIP(embeddings.shape[1])
indice.add(embeddings)
print(f"Construcción del índice: {(time.perf_counter() - inicio) * 1000:.2f} ms ({indice.ntotal} vectores)")


def buscar_numpy():
    scores = embeddings @ consulta
    ids = np.argsort(-scores)[:TOP_K]
    return ids, scores[ids]


def buscar_faiss():
    # FAISS espera una matriz (n_consultas, dimensión) y devuelve (scores, ids).
    scores, ids = indice.search(consulta[None, :], TOP_K)
    return ids[0], scores[0]


ids_np, scores_np = buscar_numpy()
ids_fa, scores_fa = buscar_faiss()

# --- Top 10 de ambos métodos ---
for nombre, ids, scores in [("NumPy", ids_np, scores_np), ("FAISS", ids_fa, scores_fa)]:
    print(f"\nTop {TOP_K} {nombre} para «{CONSULTA}»:")
    for pos, (i, s) in enumerate(zip(ids, scores), start=1):
        print(f"{pos:2d}. {catalogo.at[i, 'product_id']}  {s:.6f}  {catalogo.at[i, 'title'][:70]}")

# --- Coincidencia y diferencia de scores ---
print("\nMismos IDs:", set(ids_np) == set(ids_fa))
print("Mismo orden:", bool((ids_np == ids_fa).all()))
print(f"Coincidencia en posición: {(ids_np == ids_fa).sum()}/{TOP_K}")
print(f"Diferencia máxima de score: {np.abs(scores_np - scores_fa).max():.2e}")


# --- Latencia: calentamiento y luego 100 búsquedas cronometradas una a una ---
def medir(funcion):
    for _ in range(CALENTAMIENTO):
        funcion()
    tiempos = []
    for _ in range(REPETICIONES):
        inicio = time.perf_counter()
        funcion()
        tiempos.append((time.perf_counter() - inicio) * 1000)
    return np.percentile(tiempos, 50), np.percentile(tiempos, 95)


print(f"\nLatencia ({CALENTAMIENTO} de calentamiento, {REPETICIONES} búsquedas, sin codificar la consulta):")
for nombre, funcion in [("NumPy", buscar_numpy), ("FAISS", buscar_faiss)]:
    p50, p95 = medir(funcion)
    print(f"{nombre}: p50 = {p50:.3f} ms, p95 = {p95:.3f} ms")
