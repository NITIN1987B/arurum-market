"""Búsqueda exacta (fuerza bruta) sobre la muestra del catálogo."""

import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

RAIZ = Path(__file__).resolve().parent.parent
CATALOGO = RAIZ / "datos" / "catalogo_muestra.csv"
CACHE = RAIZ / ".cache" / "muestra_e5_small.npz"  # ignorada por Git
MODELO = "intfloat/multilingual-e5-small"
CONSULTA = "zapatillas deportivas para correr"
TOP_K = 5

# keep_default_na=False: un valor vacío sigue siendo "" y no "nan".
catalogo = pd.read_csv(CATALOGO, dtype=str, keep_default_na=False)
record_ids = catalogo["record_id"].to_numpy(dtype=str)
pasajes = ["passage: " + texto for texto in catalogo["text"]]

# La huella cambia si cambian el modelo, los IDs o los textos: invalida la caché.
huella = hashlib.sha256(
    "\0".join([MODELO, *record_ids, *pasajes]).encode("utf-8")
).hexdigest()

modelo = SentenceTransformer(MODELO, device="cuda")

embeddings = None
if CACHE.exists():
    with np.load(CACHE) as datos:
        if str(datos["huella"]) == huella:
            embeddings = datos["embeddings"]
            print(f"Embeddings leídos de la caché: {CACHE.relative_to(RAIZ)}")

if embeddings is None:
    inicio = time.perf_counter()
    embeddings = modelo.encode(
        pasajes,
        batch_size=32,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    print(f"Tiempo de generación: {time.perf_counter() - inicio:.2f} s")
    CACHE.parent.mkdir(exist_ok=True)
    # La fila i de la matriz corresponde a record_ids[i].
    np.savez(CACHE, embeddings=embeddings, record_ids=record_ids, huella=huella)
    print(f"Caché guardada en: {CACHE.relative_to(RAIZ)}")

print("Matriz:", embeddings.shape)

# Codificación de la consulta (se mide aparte de la búsqueda).
inicio = time.perf_counter()
consulta = modelo.encode("query: " + CONSULTA, normalize_embeddings=True)
print(f"Tiempo de codificación de la consulta: {(time.perf_counter() - inicio) * 1000:.2f} ms")

# Búsqueda: con vectores normalizados, el producto matricial es el coseno.
inicio = time.perf_counter()
scores = embeddings @ consulta
mejores = np.argsort(-scores)[:TOP_K]
print(f"Tiempo de búsqueda: {(time.perf_counter() - inicio) * 1000:.2f} ms")

print(f"\nTop {TOP_K} para «{CONSULTA}»:")
for posicion, i in enumerate(mejores, start=1):
    fila = catalogo.iloc[i]
    print(f"{posicion}. {fila['product_id']}  {scores[i]:.4f}  {fila['title']}")
