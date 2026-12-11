"""Diagnostica la baja fidelidad HNSW de la consulta 38249 (experimento 05)."""

import json
from pathlib import Path

import faiss
import numpy as np

from aurum_market import data, embeddings

RAIZ = Path(__file__).resolve().parent.parent
SALIDA = RAIZ / "resultados" / "06_diagnostico_38249.json"
CONSULTA_ID = "38249"
TOP_K = 10
M = 16
EF_CONSTRUCTION = 100
EF_SEARCH = [10, 32, 64, 128, 256]

# Mismas condiciones que el experimento 05.
faiss.omp_set_num_threads(1)

catalogo = data.cargar_catalogo()
consultas = data.cargar_consultas()
modelo = embeddings.cargar_modelo()
matriz, info = embeddings.obtener_embeddings(catalogo, modelo)  # reutiliza la caché
matriz = np.ascontiguousarray(matriz, dtype=np.float32)
vectores = np.ascontiguousarray(
    embeddings.codificar_consultas(modelo, consultas["query_text"].tolist()), dtype=np.float32
)
query_ids = consultas["query_id"].tolist()
posicion = query_ids.index(CONSULTA_ID)
consulta = vectores[posicion : posicion + 1]
n, dim = matriz.shape
print(f"Consulta {CONSULTA_ID}: «{consultas['query_text'][posicion]}» (origen caché: {info['origen']})\n")

resultado = {"consulta_id": CONSULTA_ID, "consulta_texto": consultas["query_text"][posicion]}

# --- 1. Correspondencia de IDs ---
alineados = bool((catalogo["record_id"].to_numpy(dtype=str) == np.load(embeddings.CACHE_CATALOGO)["record_ids"]).all())
flat = faiss.IndexFlatIP(dim)
flat.add(matriz)
scores_flat, ids_flat = flat.search(vectores, TOP_K)
exactos_numpy = np.argsort(-(matriz @ consulta[0]))[:TOP_K]
resultado["ids"] = {
    "cache_alineada_con_catalogo": alineados,
    "product_id_unicos": bool(catalogo["product_id"].is_unique),
    "flat_igual_a_numpy": bool((ids_flat[posicion] == exactos_numpy).all()),
}

# --- 2. Métrica y normalización ---
hnsw = faiss.IndexHNSWFlat(dim, M, faiss.METRIC_INNER_PRODUCT)
hnsw.hnsw.efConstruction = EF_CONSTRUCTION
hnsw.add(matriz)
normas = np.linalg.norm(matriz, axis=1)
resultado["metrica"] = {
    "flat_es_producto_interno": flat.metric_type == faiss.METRIC_INNER_PRODUCT,
    "hnsw_es_producto_interno": hnsw.metric_type == faiss.METRIC_INNER_PRODUCT,
    "norma_consulta": float(np.linalg.norm(consulta)),
    "norma_matriz_min": float(normas.min()),
    "norma_matriz_max": float(normas.max()),
    "hnsw_ntotal": int(hnsw.ntotal),
    "hnsw_nivel_maximo": int(hnsw.hnsw.max_level),
}

# --- 3. Empates alrededor del corte (puesto 10 / 11) ---
todos = matriz @ consulta[0]
orden = np.sort(todos)[::-1]
corte = float(orden[TOP_K - 1])
resultado["empates"] = {
    "score_puesto_10": corte,
    "score_puesto_11": float(orden[TOP_K]),
    "hueco_10_11": float(orden[TOP_K - 1] - orden[TOP_K]),
    "vecinos_a_menos_de_1e-6_del_corte": int((np.abs(todos - corte) < 1e-6).sum()),
    "textos_repetidos_en_top_20": int(20 - catalogo["text"].iloc[np.argsort(-todos)[:20]].nunique()),
    "scores_top_10": [float(s) for s in orden[:TOP_K]],
}

# --- 4. efSearch efectivo y fidelidad para cada valor ---
exactos = set(ids_flat[posicion])
ef_resultados = []
for ef in EF_SEARCH + [n]:  # ef = n es un control: explora todo lo alcanzable
    hnsw.hnsw.efSearch = ef
    _, ids = hnsw.search(consulta, TOP_K)
    # Mismo ef pasado como parámetro de la búsqueda (debe dar lo mismo).
    parametros = faiss.SearchParametersHNSW()
    parametros.efSearch = ef
    _, ids_param = hnsw.search(consulta, TOP_K, params=parametros)
    ef_resultados.append({
        "efSearch_pedido": ef,
        "efSearch_leido_del_indice": int(hnsw.hnsw.efSearch),
        "ann_at_10": len(exactos & set(ids[0])) / TOP_K,
        "igual_con_parametro_por_busqueda": bool((ids == ids_param).all()),
        "product_ids": catalogo["product_id"].to_numpy()[ids[0]].tolist(),
    })
resultado["efSearch_consulta"] = ef_resultados
resultado["exactos_product_ids"] = catalogo["product_id"].to_numpy()[ids_flat[posicion]].tolist()

# --- 5. Mismo barrido para las 8 consultas (contexto) ---
por_consulta = {}
for ef in EF_SEARCH:
    hnsw.hnsw.efSearch = ef
    _, ids = hnsw.search(vectores, TOP_K)
    por_consulta[str(ef)] = {
        q: len(set(a) & set(b)) / TOP_K for q, a, b in zip(query_ids, ids, ids_flat)
    }
resultado["ann_at_10_todas_las_consultas"] = por_consulta

SALIDA.parent.mkdir(exist_ok=True)
with open(SALIDA, "w", encoding="utf-8") as f:
    json.dump(resultado, f, ensure_ascii=False, indent=2)

# --- Resumen ---
print("IDs:", resultado["ids"])
print("Métrica:", resultado["metrica"])
print("Empates:", {k: v for k, v in resultado["empates"].items() if k != "scores_top_10"})
print("\n| efSearch pedido | leído | ANN@10 (38249) | igual con params |")
print("|---|---|---|---|")
for r in ef_resultados:
    print(f"| {r['efSearch_pedido']} | {r['efSearch_leido_del_indice']} | {r['ann_at_10']:.1f} | {r['igual_con_parametro_por_busqueda']} |")
print("\nANN@10 de las 8 consultas por efSearch:")
for ef, d in por_consulta.items():
    print(f"ef={ef}: media {np.mean(list(d.values())):.3f}  {list(d.values())}")
print(f"\nGuardado en {SALIDA.relative_to(RAIZ)}")
