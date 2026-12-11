"""Compara IndexFlatIP (exacto) con IndexHNSWFlat (aproximado) en FAISS."""

import time
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

RAIZ = Path(__file__).resolve().parent.parent
CATALOGO = RAIZ / "datos" / "catalogo_muestra.csv"
CONSULTAS = RAIZ / "datos" / "consultas_desarrollo.csv"
CACHE = RAIZ / ".cache" / "muestra_e5_small.npz"  # creada por 02_busqueda_exacta.py
MODELO = "intfloat/multilingual-e5-small"
TOP_K = 10
M = 16
EF_CONSTRUCTION = 100
EF_SEARCH = [10, 32, 64]
CALENTAMIENTO = 3  # rondas completas sobre las consultas, sin cronometrar
RONDAS = 25  # rondas cronometradas: 25 x 8 consultas = 200 búsquedas por índice

# Un solo hilo en todos los índices: mismas condiciones y construcción HNSW reproducible.
faiss.omp_set_num_threads(1)

# --- Datos: se reutiliza la caché, no se regeneran embeddings ---
if not CACHE.exists():
    raise SystemExit(f"Falta {CACHE.relative_to(RAIZ)}: ejecuta antes 02_busqueda_exacta.py")

catalogo = pd.read_csv(CATALOGO, dtype=str, keep_default_na=False)
with np.load(CACHE) as datos:
    embeddings = np.ascontiguousarray(datos["embeddings"], dtype=np.float32)
    record_ids = datos["record_ids"]
assert (record_ids == catalogo["record_id"].to_numpy(dtype=str)).all(), "caché desalineada"

# --- Consultas: se codifican todas una vez, fuera de las latencias ---
consultas = pd.read_csv(CONSULTAS, dtype=str, keep_default_na=False)
modelo = SentenceTransformer(MODELO, device="cuda")
vectores = modelo.encode(
    ["query: " + texto for texto in consultas["query_text"]], normalize_embeddings=True
)
vectores = np.ascontiguousarray(vectores, dtype=np.float32)
dim = embeddings.shape[1]
print(f"Catálogo: {embeddings.shape}, consultas de desarrollo: {len(vectores)}\n")


def medir_latencia(indice):
    """Latencia de búsquedas individuales (una consulta cada vez), en ms."""
    for _ in range(CALENTAMIENTO):
        for v in vectores:
            indice.search(v[None, :], TOP_K)
    tiempos = []
    for _ in range(RONDAS):
        for v in vectores:
            inicio = time.perf_counter()
            indice.search(v[None, :], TOP_K)
            tiempos.append((time.perf_counter() - inicio) * 1000)
    return np.percentile(tiempos, 50), np.percentile(tiempos, 95)


# --- Flat: oráculo exacto contra el que se mide la fidelidad ---
inicio = time.perf_counter()
flat = faiss.IndexFlatIP(dim)
flat.add(embeddings)
build_flat = (time.perf_counter() - inicio) * 1000

_, ids_flat = flat.search(vectores, TOP_K)
p50, p95 = medir_latencia(flat)
filas = [("Flat", "-", build_flat, 1.0, p50, p95)]

# --- HNSW: se construye un único grafo y se cambia efSearch entre mediciones ---
inicio = time.perf_counter()
hnsw = faiss.IndexHNSWFlat(dim, M, faiss.METRIC_INNER_PRODUCT)
hnsw.hnsw.efConstruction = EF_CONSTRUCTION  # debe fijarse antes de añadir vectores
hnsw.add(embeddings)
build_hnsw = (time.perf_counter() - inicio) * 1000

for ef in EF_SEARCH:
    hnsw.hnsw.efSearch = ef
    _, ids_hnsw = hnsw.search(vectores, TOP_K)
    # ANN@10: fracción media de los 10 vecinos exactos que HNSW también devuelve.
    fidelidad = np.mean([len(set(a) & set(b)) / TOP_K for a, b in zip(ids_hnsw, ids_flat)])
    p50, p95 = medir_latencia(hnsw)
    filas.append(("HNSW", ef, build_hnsw, fidelidad, p50, p95))

# --- Tabla comparativa ---
print(f"HNSW: M={M}, efConstruction={EF_CONSTRUCTION}. Un hilo, {RONDAS * len(vectores)} búsquedas por índice.\n")
print("| Índice | efSearch | Construcción (ms) | ANN@10 | p50 (ms) | p95 (ms) |")
print("|---|---|---|---|---|---|")
for nombre, ef, build, fid, p50, p95 in filas:
    print(f"| {nombre} | {ef} | {build:.2f} | {fid:.3f} | {p50:.3f} | {p95:.3f} |")
