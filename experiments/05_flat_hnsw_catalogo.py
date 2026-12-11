"""Repite la comparación Flat/HNSW del experimento 04 sobre el catálogo completo."""

import json
import platform
import time
from pathlib import Path

import faiss
import numpy as np
import torch

from aurum_market import data, embeddings

RAIZ = Path(__file__).resolve().parent.parent
SALIDA = RAIZ / "resultados" / "05_flat_hnsw_catalogo.json"
TOP_K = 10
M = 16
EF_CONSTRUCTION = 100
EF_SEARCH = [10, 32, 64]
CALENTAMIENTO = 3  # rondas completas sobre las consultas, sin cronometrar
RONDAS = 25  # rondas cronometradas: 25 x 8 consultas = 200 búsquedas por índice

# Mismas condiciones que el experimento 04: un solo hilo en todos los índices.
faiss.omp_set_num_threads(1)

# --- Datos y embeddings ---
catalogo = data.cargar_catalogo()
consultas = data.cargar_consultas()
modelo = embeddings.cargar_modelo()
matriz, info_emb = embeddings.obtener_embeddings(catalogo, modelo)
matriz = np.ascontiguousarray(matriz, dtype=np.float32)

# Las consultas se codifican una vez, fuera de las latencias.
vectores = np.ascontiguousarray(
    embeddings.codificar_consultas(modelo, consultas["query_text"].tolist()), dtype=np.float32
)
dim = matriz.shape[1]
product_ids = catalogo["product_id"].to_numpy()
query_ids = consultas["query_id"].tolist()

# --- Verificación de los embeddings ---
normas = np.linalg.norm(matriz, axis=1)
verificacion = {
    "forma": list(matriz.shape),
    "dtype": str(matriz.dtype),
    "registros_catalogo": len(catalogo),
    "nan_o_inf": int((~np.isfinite(matriz)).sum()),
    "norma_min": float(normas.min()),
    "norma_max": float(normas.max()),
    "inactivos": int((~catalogo["active"]).sum()),
    "brand_ausentes": int(catalogo["brand"].isna().sum()),
    "color_ausentes": int(catalogo["color"].isna().sum()),
}
print("Verificación:", json.dumps(verificacion))
print(f"Embeddings: {info_emb['origen']}, {info_emb['segundos']:.2f} s\n")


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
    return float(np.percentile(tiempos, 50)), float(np.percentile(tiempos, 95))


def recuperados(ids):
    """Convierte posiciones de FAISS en product_id, por consulta."""
    return {q: product_ids[fila].tolist() for q, fila in zip(query_ids, ids)}


metricas = {}
ids_recuperados = {}

# --- Flat: oráculo exacto ---
inicio = time.perf_counter()
flat = faiss.IndexFlatIP(dim)
flat.add(matriz)
build_flat = (time.perf_counter() - inicio) * 1000
_, ids_flat = flat.search(vectores, TOP_K)
p50, p95 = medir_latencia(flat)
metricas["Flat"] = {
    "construccion_ms": build_flat, "ann_at_10": 1.0, "ann_at_10_por_consulta": [1.0] * len(vectores),
    "latencia_p50_ms": p50, "latencia_p95_ms": p95,
}
ids_recuperados["Flat"] = recuperados(ids_flat)

# --- HNSW: un único grafo, se cambia efSearch entre mediciones ---
inicio = time.perf_counter()
hnsw = faiss.IndexHNSWFlat(dim, M, faiss.METRIC_INNER_PRODUCT)
hnsw.hnsw.efConstruction = EF_CONSTRUCTION  # antes de añadir vectores
hnsw.add(matriz)
build_hnsw = (time.perf_counter() - inicio) * 1000

for ef in EF_SEARCH:
    hnsw.hnsw.efSearch = ef
    _, ids_hnsw = hnsw.search(vectores, TOP_K)
    # ANN@10 por consulta: fracción de los 10 vecinos exactos que HNSW devuelve.
    por_consulta = [len(set(a) & set(b)) / TOP_K for a, b in zip(ids_hnsw, ids_flat)]
    p50, p95 = medir_latencia(hnsw)
    nombre = f"HNSW_ef{ef}"
    metricas[nombre] = {
        "construccion_ms": build_hnsw, "ann_at_10": float(np.mean(por_consulta)),
        "ann_at_10_por_consulta": por_consulta, "latencia_p50_ms": p50, "latencia_p95_ms": p95,
    }
    ids_recuperados[nombre] = recuperados(ids_hnsw)

# --- Guardar configuración, entorno, métricas e IDs recuperados ---
resultado = {
    "configuracion": {
        "modelo": embeddings.MODELO, "dimension": dim, "metrica": "producto interno (coseno, vectores normalizados)",
        "prefijo_pasaje": embeddings.PREFIJO_PASAJE, "prefijo_consulta": embeddings.PREFIJO_CONSULTA,
        "batch_size": embeddings.BATCH_SIZE, "max_seq_length": modelo.max_seq_length,
        "catalogo": data.CATALOGO_COMPLETO.name, "registros": len(catalogo),
        "consultas": "consultas_desarrollo.csv", "n_consultas": len(vectores), "top_k": TOP_K,
        "hnsw": {"M": M, "efConstruction": EF_CONSTRUCTION, "efSearch": EF_SEARCH},
        "hilos_faiss": 1, "calentamiento_rondas": CALENTAMIENTO,
        "rondas_medidas": RONDAS, "busquedas_por_indice": RONDAS * len(vectores),
    },
    "entorno": {
        "python": platform.python_version(), "so": platform.platform(),
        "faiss": faiss.__version__, "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    },
    "verificacion_embeddings": verificacion,
    "embeddings": info_emb,
    "metricas": metricas,
    "ids_recuperados": ids_recuperados,
}
SALIDA.parent.mkdir(exist_ok=True)
with open(SALIDA, "w", encoding="utf-8") as f:
    json.dump(resultado, f, ensure_ascii=False, indent=2)
print(f"Resultados guardados en {SALIDA.relative_to(RAIZ)}\n")

# --- Tabla comparativa ---
print("| Índice | Construcción (ms) | ANN@10 | p50 (ms) | p95 (ms) |")
print("|---|---|---|---|---|")
for nombre, m in metricas.items():
    print(
        f"| {nombre} | {m['construccion_ms']:.2f} | {m['ann_at_10']:.3f} "
        f"| {m['latencia_p50_ms']:.3f} | {m['latencia_p95_ms']:.3f} |"
    )
