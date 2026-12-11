"""Persistencia, búsqueda filtrada, gestión de errores y comparación Qdrant HNSW vs FAISS Flat."""

import json
import time
import urllib.request
from pathlib import Path

import faiss
import numpy as np
import pandas as pd

from aurum_market import data, embeddings, search, storage

RAIZ = Path(__file__).resolve().parent.parent
SALIDA = RAIZ / "resultados" / "08_qdrant_busqueda.json"
TOP_K = 10
HNSW_EF = [32, 64, 128, 256]
CALENTAMIENTO = 3  # rondas completas sobre las consultas, sin cronometrar
RONDAS = 25  # 25 x 8 consultas = 200 búsquedas por configuración
COLECCION_VACIA = "aurum_products_prueba_vacia"

faiss.omp_set_num_threads(1)  # mismas condiciones que 05/06 para el oráculo
resultado = {}

catalogo = data.cargar_catalogo()
product_ids = catalogo["product_id"].to_numpy()
posicion_de = {rid: i for i, rid in enumerate(catalogo["record_id"])}
matriz, _ = embeddings.obtener_embeddings(catalogo, solo_cache=True)  # no regenera
matriz = np.ascontiguousarray(matriz, dtype=np.float32)
modelo = embeddings.cargar_modelo()
cliente = storage.conectar()

# --- 1. Persistencia: estado tras el reinicio del contenedor ---
inicial = storage.estado(cliente)
resultado["estado_tras_reinicio"] = inicial
assert inicial["recuento_exacto"] == len(catalogo), "se han perdido puntos"
assert inicial["indexed_vectors_count"] > 0, "no hay vectores indexados"
print("Persistencia:", json.dumps({k: inicial[k] for k in ("status", "points_count", "indexed_vectors_count", "recuento_exacto")}))

# --- 2. Gestión de errores ---
errores = {}
vector = embeddings.codificar_consultas(modelo, ["prueba"])[0]

# Conexión no disponible: puerto cerrado, sin tocar el contenedor.
try:
    storage.conectar("http://localhost:6399", timeout=3)
except storage.ConexionNoDisponible as error:
    errores["conexion_no_disponible"] = str(error)[:120]

# Colección inexistente.
try:
    search.buscar_vector(cliente, vector, nombre="no_existe")
except search.ColeccionNoExiste as error:
    errores["coleccion_inexistente"] = str(error)

# Colección vacía (se crea una de prueba con nombre explícito y no se borra).
storage.asegurar_coleccion(cliente, COLECCION_VACIA, aplicar=True)
try:
    search.buscar_vector(cliente, vector, nombre=COLECCION_VACIA)
except search.ColeccionVacia as error:
    errores["coleccion_vacia"] = str(error)

# Filtro sin resultados: lista vacía, sin excepción.
vacia = search.buscar_vector(cliente, vector, marca="MarcaQueNoExiste")
errores["filtro_sin_resultados"] = f"{len(vacia)} resultados"
resultado["errores_gestionados"] = errores
for nombre, mensaje in errores.items():
    print(f"Error gestionado [{nombre}]: {mensaje}")

# --- 3. Consultas filtradas: deben cumplir su restricción ---
filtradas = pd.read_csv(data.DATOS / "consultas_filtradas.csv", dtype=str, keep_default_na=False)
vectores_filtradas = embeddings.codificar_consultas(modelo, filtradas["query_text"].tolist())
resultado["consultas_filtradas"] = []
print("\nConsultas filtradas:")
for (_, fila), vector in zip(filtradas.iterrows(), vectores_filtradas):
    assert fila["filter_field"] == "brand" and fila["filter_operator"] == "equals"
    con_filtro = search.buscar_vector(cliente, vector, top_k=TOP_K, marca=fila["filter_value"])
    sin_filtro = search.buscar_vector(cliente, vector, top_k=TOP_K)
    cumple = len(con_filtro) == TOP_K and all(r["brand"] == fila["filter_value"] for r in con_filtro)
    otras_marcas = sorted({r["brand"] for r in sin_filtro if r["brand"] != fila["filter_value"]}, key=str)
    print(
        f"{fila['workload_id']} marca={fila['filter_value']}: {len(con_filtro)} resultados, "
        f"cumplen={cumple}; sin filtro, {len(otras_marcas)} marcas distintas en el top {TOP_K}"
    )
    assert cumple, f"{fila['workload_id']} no cumple el filtro"
    resultado["consultas_filtradas"].append({
        "workload_id": fila["workload_id"], "query_text": fila["query_text"], "marca": fila["filter_value"],
        "cumple": cumple, "resultados": con_filtro, "marcas_distintas_sin_filtro": [str(m) for m in otras_marcas],
    })

# --- 4. Qdrant vs FAISS Flat con las 8 consultas de desarrollo ---
consultas = data.cargar_consultas()
query_ids = consultas["query_id"].tolist()
vectores = np.ascontiguousarray(
    embeddings.codificar_consultas(modelo, consultas["query_text"].tolist()), dtype=np.float32
)
flat = faiss.IndexFlatIP(matriz.shape[1])
flat.add(matriz)
scores_flat, ids_flat = flat.search(vectores, TOP_K)


def recuperar(**opciones):
    """Top-K de Qdrant para las 8 consultas (posiciones del catálogo y scores)."""
    posiciones, scores = [], []
    for v in vectores:
        r = search.buscar_vector(cliente, v, top_k=TOP_K, con_payload=False, comprobar=False, **opciones)
        posiciones.append([posicion_de[x["record_id"]] for x in r])
        scores.append([x["score"] for x in r])
    return np.array(posiciones), np.array(scores)


def latencia(**opciones):
    """p50/p95 de búsquedas individuales (incluyen HTTP; sin codificar la consulta)."""
    for _ in range(CALENTAMIENTO):
        for v in vectores:
            search.buscar_vector(cliente, v, top_k=TOP_K, con_payload=False, comprobar=False, **opciones)
    tiempos = []
    for _ in range(RONDAS):
        for v in vectores:
            inicio = time.perf_counter()
            search.buscar_vector(cliente, v, top_k=TOP_K, con_payload=False, comprobar=False, **opciones)
            tiempos.append((time.perf_counter() - inicio) * 1000)
    return float(np.percentile(tiempos, 50)), float(np.percentile(tiempos, 95))


comparacion = {}
configuraciones = [("exacta", {"exacta": True})] + [(f"hnsw_ef{ef}", {"hnsw_ef": ef}) for ef in HNSW_EF]
for nombre, opciones in configuraciones:
    ids, scores = recuperar(**opciones)
    por_consulta = [len(set(a) & set(b)) / TOP_K for a, b in zip(ids, ids_flat)]
    p50, p95 = latencia(**opciones)
    comparacion[nombre] = {
        "ann_at_10": float(np.mean(por_consulta)),
        "ann_at_10_por_consulta": dict(zip(query_ids, por_consulta)),
        "dif_max_score_vs_flat": float(np.abs(scores - scores_flat).max()),
        "latencia_p50_ms": p50, "latencia_p95_ms": p95,
        "ids_recuperados": {q: product_ids[fila].tolist() for q, fila in zip(query_ids, ids)},
    }
comparacion["flat_faiss"] = {
    "ids_recuperados": {q: product_ids[fila].tolist() for q, fila in zip(query_ids, ids_flat)}
}
resultado["comparacion_qdrant_vs_flat"] = comparacion

# Qdrant exacto debe coincidir con Flat (valida IDs y métrica antes de medir HNSW).
assert comparacion["exacta"]["ann_at_10"] == 1.0, "Qdrant exacto no coincide con Flat"

# ¿Se usa HNSW? Vectores indexados > 0 y algún hnsw_ef con fidelidad < exacta.
final = storage.estado(cliente)
perdida = any(comparacion[f"hnsw_ef{ef}"]["ann_at_10"] < 1.0 for ef in HNSW_EF)
resultado["hnsw_verificacion"] = {
    "indexed_vectors_count": final["indexed_vectors_count"],
    "points_count": final["points_count"],
    "fraccion_indexada": final["indexed_vectors_count"] / final["points_count"],
    "hay_perdida_ann_con_algun_ef": perdida,
}
# Evidencia adicional: tipo de cada segmento según la telemetría del servidor y
# fidelidad con hnsw_ef muy bajos (la búsqueda exacta ignora hnsw_ef).
telemetria = json.load(urllib.request.urlopen("http://localhost:6333/telemetry?details_level=5", timeout=10))
coleccion = next(c for c in telemetria["result"]["collections"]["collections"] if c["id"] == storage.COLECCION)
resultado["hnsw_verificacion"]["segmentos"] = [
    {k: s["info"].get(k) for k in ("segment_type", "num_vectors", "num_indexed_vectors")}
    for shard in coleccion["shards"] for s in shard["local"]["segments"]
]
resultado["hnsw_verificacion"]["ann_at_10_con_ef_bajo"] = {}
for ef in (1, 4, 16):
    ids, _ = recuperar(hnsw_ef=ef)
    resultado["hnsw_verificacion"]["ann_at_10_con_ef_bajo"][str(ef)] = float(
        np.mean([len(set(a) & set(b)) / TOP_K for a, b in zip(ids, ids_flat)])
    )
resultado["configuracion_servidor"] = final
resultado["configuracion"] = {
    "coleccion": storage.COLECCION, "top_k": TOP_K, "hnsw_ef": HNSW_EF,
    "calentamiento_rondas": CALENTAMIENTO, "rondas": RONDAS, "busquedas_por_config": RONDAS * len(vectores),
    "latencias": "incluyen HTTP a Qdrant; no comparables con FAISS en proceso",
    "oraculo": "FAISS IndexFlatIP, 1 hilo, sobre la caché de embeddings",
    "coleccion_vacia_de_prueba": COLECCION_VACIA,
}

SALIDA.parent.mkdir(exist_ok=True)
with open(SALIDA, "w", encoding="utf-8") as f:
    json.dump(resultado, f, ensure_ascii=False, indent=2)

print(f"\nHNSW: {json.dumps(resultado['hnsw_verificacion'])}")
print("\n| Configuración | ANN@10 | 38249 | dif. máx. score | p50 (ms) | p95 (ms) |")
print("|---|---|---|---|---|---|")
for nombre, m in comparacion.items():
    if "ann_at_10" in m:
        print(
            f"| {nombre} | {m['ann_at_10']:.3f} | {m['ann_at_10_por_consulta']['38249']:.1f} "
            f"| {m['dif_max_score_vs_flat']:.1e} | {m['latencia_p50_ms']:.2f} | {m['latencia_p95_ms']:.2f} |"
        )
print(f"\nGuardado en {SALIDA.relative_to(RAIZ)}")
