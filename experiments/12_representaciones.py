"""Compara dos representaciones del catálogo: columna `text` (actual) frente a solo `title`.

Mismo modelo (multilingual-e5-small), prefijos, normalización y FAISS Flat; 15.000 productos
y 8 consultas de desarrollo. Reutiliza los embeddings originales (caché) y solo genera los de
`title`. No modifica la caché, la colección ni config.toml.
Salida: resultados/12_representaciones.json
"""

import json
import time

import faiss
import numpy as np

from aurum_market import data, embeddings, evaluation

TOP_K = 10
# Medición anterior (no repetida): generación de los embeddings de `text` con CUDA.
SEGUNDOS_TEXT_ANTERIOR = 72.83

catalogo = data.cargar_catalogo()
consultas = data.cargar_consultas()
juicios = evaluation.cargar_juicios(data.DATOS / "relevancias_desarrollo.csv")
query_ids = consultas["query_id"].tolist()
product_ids = catalogo["product_id"].to_numpy()
titulo = dict(zip(catalogo["product_id"], catalogo["title"]))

modelo = embeddings.cargar_modelo()
vectores = np.ascontiguousarray(embeddings.codificar_consultas(modelo, consultas["query_text"].tolist()), dtype=np.float32)

matriz_text, _ = embeddings.obtener_embeddings(catalogo, solo_cache=True)  # embeddings originales
inicio = time.perf_counter()
matriz_title = np.ascontiguousarray(embeddings.codificar_pasajes(modelo, catalogo["title"].tolist()), dtype=np.float32)
segundos_title = time.perf_counter() - inicio
embeddings.validar_embeddings(matriz_title, len(catalogo))
print(f"Embeddings de title: {segundos_title:.1f} s (text, medición anterior: {SEGUNDOS_TEXT_ANTERIOR} s)")

rankings, medias, por_consulta = {}, {}, {}
for nombre, matriz in (("text", matriz_text), ("title", matriz_title)):
    indice = faiss.IndexFlatIP(matriz.shape[1])
    indice.add(np.ascontiguousarray(matriz, dtype=np.float32))
    _, posiciones = indice.search(vectores, TOP_K)
    rankings[nombre] = {q: product_ids[f].tolist() for q, f in zip(query_ids, posiciones)}
    r = evaluation.evaluar_ranking(rankings[nombre], juicios, TOP_K)
    medias[nombre], por_consulta[nombre] = r["media"], r["por_consulta"]

etiqueta = lambda q, p: juicios[q][p][0] if p in juicios[q] else "sin juicio"
diferencias = {}
for q in query_ids:
    a, b = rankings["text"][q], rankings["title"][q]
    diferencias[q] = {
        "texto": consultas.loc[consultas["query_id"] == q, "query_text"].iloc[0],
        "solape_top10": len(set(a) & set(b)) / TOP_K,
        "ndcg_text": por_consulta["text"][q]["ndcg_at_10"], "ndcg_title": por_consulta["title"][q]["ndcg_at_10"],
        "judged_text": por_consulta["text"][q]["judged_at_10"], "judged_title": por_consulta["title"][q]["judged_at_10"],
        "solo_title": [{"product_id": p, "esci": etiqueta(q, p), "titulo": titulo[p][:70]} for p in b if p not in a],
        "solo_text": [{"product_id": p, "esci": etiqueta(q, p), "titulo": titulo[p][:70]} for p in a if p not in b],
    }

claves = ("ndcg_at_10", "recall_at_10", "mrr_at_10", "judged_at_10", "ndcg_condensado")
for nombre in ("text", "title"):
    print(nombre, {k: round(medias[nombre][k], 4) for k in claves})
for q, d in diferencias.items():
    print(f"{q}: solape {d['solape_top10']:.1f} | nDCG text {d['ndcg_text']:.3f} -> title {d['ndcg_title']:.3f} | judged {d['judged_text']} -> {d['judged_title']}")

salida = {
    "configuracion": {"modelo": embeddings.MODELO, "prefijo_pasaje": embeddings.PREFIJO_PASAJE,
                      "prefijo_consulta": embeddings.PREFIJO_CONSULTA, "normalizados": True, "indice": "FAISS IndexFlatIP",
                      "productos": len(catalogo), "consultas": len(query_ids)},
    "tiempos": {"text_segundos": SEGUNDOS_TEXT_ANTERIOR,
                "text_origen": "medición anterior (generación original con CUDA, no repetida)",
                "title_segundos": round(segundos_title, 2), "title_origen": "medido en esta ejecución"},
    "media": medias, "por_consulta": {n: {q: v for q, v in d.items()} for n, d in por_consulta.items()},
    "diferencias_por_consulta": diferencias, "ids_top10": rankings,
}
(data.RAIZ / "resultados" / "12_representaciones.json").write_text(
    json.dumps(salida, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
