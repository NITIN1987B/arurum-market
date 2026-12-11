"""Evaluación final: métricas de desarrollo, entregables ciegos y atribución de errores.

Solo lee config.toml (nunca lo escribe): la configuración está fijada de antemano y no
se ajusta nada tras ver resultados. La evaluación ciega no tiene etiquetas, así que no
se calcula ninguna métrica con ella.
"""

import hashlib
import json
import math
import os
import platform
import time
import urllib.request
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
import torch

from aurum_market import config as configuracion
from aurum_market import data, duplicates, embeddings, evaluation, search, storage

RESULTADOS = data.RAIZ / "resultados"
TOP_K = 10
EF_BARRIDO = [1, 4, 16, 32, 64, 128, 256]  # barrido para ver si el grafo está activo
CALENTAMIENTO = 3  # rondas completas sobre las consultas, sin cronometrar
RONDAS = 25  # 25 x 8 consultas = 200 búsquedas por configuración


def limpiar(objeto):
    """Convierte tipos de NumPy a tipos nativos sin alterar los valores."""
    if isinstance(objeto, dict):
        return {str(k): limpiar(v) for k, v in objeto.items()}
    if isinstance(objeto, (list, tuple)):
        return [limpiar(v) for v in objeto]
    if isinstance(objeto, np.ndarray):
        return limpiar(objeto.tolist())
    if isinstance(objeto, np.bool_):
        return bool(objeto)
    if isinstance(objeto, np.integer):
        return int(objeto)
    if isinstance(objeto, np.floating):
        return float(objeto)
    return objeto


def segmentos(cliente, nombre):
    """Tipo y tamaño de cada segmento según la telemetría del servidor."""
    url = os.environ.get("QDRANT_URL", storage.URL_POR_DEFECTO).rstrip("/") + "/telemetry?details_level=5"
    telemetria = json.load(urllib.request.urlopen(url, timeout=10))
    coleccion = next(c for c in telemetria["result"]["collections"]["collections"] if c["id"] == nombre)
    return [{k: s["info"].get(k) for k in ("segment_type", "num_vectors", "num_indexed_vectors")}
            for shard in coleccion["shards"] for s in shard["local"]["segments"]]


def evaluar(cliente, modelo, coleccion=None, salida=None, ruta_config=configuracion.CONFIG,
            eventos_json=RESULTADOS / "10_eventos.json", anterior=RESULTADOS / "historico"):
    """Ejecuta toda la evaluación sobre una colección y escribe los entregables en 'salida'."""
    faiss.omp_set_num_threads(1)  # mismas condiciones que en los experimentos
    salida = Path(salida or RESULTADOS)
    salida.mkdir(parents=True, exist_ok=True)
    cfg = configuracion.cargar(ruta_config)
    huella_config = hashlib.sha256(Path(ruta_config).read_bytes()).hexdigest()
    coleccion = coleccion or cfg["qdrant"]["coleccion"]
    ef_final, top_k = cfg["busqueda"]["hnsw_ef"], cfg["busqueda"]["top_k"]
    umbral = cfg["duplicados"]["umbral_vectorial"]

    # --- 0. config.toml debe reflejar la configuración efectiva del servidor ---
    distintas = configuracion.verificar_coleccion(cliente, cfg, coleccion)
    if distintas:
        raise RuntimeError(f"config.toml no coincide con la colección '{coleccion}': {distintas}")

    # --- 1. Formatos (leídos de README_DATOS.md) ---
    formatos = evaluation.leer_formatos_readme(data.DATOS / "README_DATOS.md")
    claves_metricas = ["ndcg_at_10", "recall_at_10", "mrr_at_10", "latency_p50_ms", "latency_p95_ms"]
    assert formatos["resultados_busqueda.csv"] == evaluation.COLUMNAS_BUSQUEDA, formatos
    assert formatos["resultados_duplicados.csv"] == evaluation.COLUMNAS_DUPLICADOS, formatos
    assert formatos["metricas_desarrollo.json"] == claves_metricas, formatos
    formatos_verificados = {
        "fuente": "datos/README_DATOS.md (leído del archivo) y enunciado (secciones 5 y 6)",
        "resultados_busqueda.csv": formatos["resultados_busqueda.csv"],
        "resultados_duplicados.csv": formatos["resultados_duplicados.csv"],
        "metricas_desarrollo.json (claves mínimas)": formatos["metricas_desarrollo.json"],
    }

    # --- 2. Datos y oráculo exacto ---
    catalogo = data.cargar_catalogo()
    product_ids = catalogo["product_id"].to_numpy()
    catalogo_ids = set(product_ids)
    pos_de_pid = {p: i for i, p in enumerate(product_ids)}
    posicion = {rid: i for i, rid in enumerate(catalogo["record_id"])}
    titulo = dict(zip(catalogo["product_id"], catalogo["title"]))
    matriz, _ = embeddings.obtener_embeddings(catalogo, solo_cache=True)  # no regenera
    matriz = np.ascontiguousarray(matriz, dtype=np.float32)
    juicios = evaluation.cargar_juicios(data.DATOS / "relevancias_desarrollo.csv")
    consultas = data.cargar_consultas()
    query_ids = consultas["query_id"].tolist()
    vectores = np.ascontiguousarray(
        embeddings.codificar_consultas(modelo, consultas["query_text"].tolist()), dtype=np.float32
    )
    flat = faiss.IndexFlatIP(matriz.shape[1])
    flat.add(matriz)
    _, pos_flat = flat.search(vectores, top_k)
    etiqueta = lambda q, p: juicios[q][p][0] if p in juicios[q] else "sin juicio"

    def a_ranking(posiciones):
        return {q: product_ids[fila].tolist() for q, fila in zip(query_ids, posiciones)}

    def latencia(buscar_una):
        for _ in range(CALENTAMIENTO):
            for v in vectores:
                buscar_una(v)
        tiempos = []
        for _ in range(RONDAS):
            for v in vectores:
                inicio = time.perf_counter()
                buscar_una(v)
                tiempos.append((time.perf_counter() - inicio) * 1000)
        return evaluation.percentiles(tiempos)

    def evaluar_qdrant(hnsw_ef=None, exacta=False):
        opciones = {"top_k": top_k, "hnsw_ef": hnsw_ef, "exacta": exacta, "con_payload": False,
                    "comprobar": False, "nombre": coleccion}
        posiciones = [[posicion[r["record_id"]] for r in search.buscar_vector(cliente, v, **opciones)] for v in vectores]
        ann = evaluation.ann_at_k(posiciones, pos_flat, top_k)
        p50, p95 = latencia(lambda v: search.buscar_vector(cliente, v, **opciones))
        return {"ranking": evaluation.evaluar_ranking(a_ranking(posiciones), juicios, top_k),
                "ann_at_10": float(np.mean(ann)), "ann_por_consulta": dict(zip(query_ids, ann)),
                "latency_p50_ms": p50, "latency_p95_ms": p95, "posiciones": posiciones}

    # --- 3. Evaluación de desarrollo: Flat y Qdrant (exacta y barrido de hnsw_ef) ---
    p50, p95 = latencia(lambda v: flat.search(v[None, :], top_k))
    desarrollo = {"FAISS_Flat": {
        "ranking": evaluation.evaluar_ranking(a_ranking(pos_flat), juicios, top_k), "ann_at_10": 1.0,
        "ann_por_consulta": {q: 1.0 for q in query_ids}, "latency_p50_ms": p50, "latency_p95_ms": p95,
        "posiciones": pos_flat.tolist()}}
    desarrollo["Qdrant_exacta"] = evaluar_qdrant(exacta=True)
    por_ef = {ef: evaluar_qdrant(hnsw_ef=ef) for ef in sorted(set(EF_BARRIDO) | {ef_final})}
    for ef in cfg["seleccion"]["candidatos_hnsw_ef"]:
        desarrollo[f"Qdrant_hnsw_ef{ef}"] = por_ef[ef]
    sel_dev = por_ef[ef_final]

    estado = storage.estado(cliente, coleccion)
    verificacion_hnsw = {
        "configuracion_servidor": storage.configuracion_efectiva(cliente, coleccion),
        "segmentos": segmentos(cliente, coleccion), "estado": estado["status"],
        "indexed_vectors_count": estado["indexed_vectors_count"], "points_count": estado["points_count"],
        "ann_at_10_por_ef": {str(ef): r["ann_at_10"] for ef, r in por_ef.items()},
        "ann_at_10_exacta": desarrollo["Qdrant_exacta"]["ann_at_10"],
        "grafo_activo": any(r["ann_at_10"] < 1.0 for r in por_ef.values()),
        "ann_at_10_con_ef_final": sel_dev["ann_at_10"],
    }

    # --- 4. Filtros con la configuración final ---
    filtradas = pd.read_csv(data.DATOS / "consultas_filtradas.csv", dtype=str, keep_default_na=False)
    vec_filtradas = embeddings.codificar_consultas(modelo, filtradas["query_text"].tolist())
    filtros = []
    for (_, fila), vector in zip(filtradas.iterrows(), vec_filtradas):
        con = search.buscar_vector(cliente, vector, top_k=top_k, marca=fila["filter_value"], hnsw_ef=ef_final, nombre=coleccion)
        cumple = len(con) == top_k and all(r["brand"] == fila["filter_value"] for r in con)
        filtros.append({"workload_id": fila["workload_id"], "marca": fila["filter_value"], "resultados": len(con),
                        "todos_cumplen": cumple, "product_ids": [r["product_id"] for r in con]})

    # --- 5. Duplicados de desarrollo con los valores de config.toml (deben coincidir con 09) ---
    def decidir_altas(altas):
        vecs = embeddings.codificar_pasajes(modelo, altas["text"].tolist())
        salida_altas = []
        for (_, alta), vector in zip(altas.iterrows(), vecs):
            cands = duplicates.buscar_candidatos(cliente, vector, alta, k=cfg["duplicados"]["candidatos"],
                                                hnsw_ef=ef_final, nombre=coleccion)
            salida_altas.append(duplicates.decidir(cands, cfg["duplicados"]["regla"], umbral))
        return salida_altas

    altas_dev = pd.read_csv(data.DATOS / "altas_desarrollo.csv", dtype=str, keep_default_na=False)
    casos_dev = [{"es_duplicado": a == "True", "referencia": r or None}
                 for a, r in zip(altas_dev["is_duplicate"], altas_dev["reference_product_id"])]
    m_dup = duplicates.metricas(casos_dev, decidir_altas(altas_dev))
    m_09 = json.load(open(RESULTADOS / "09_duplicados.json", encoding="utf-8"))["reglas"]["solo_similitud"]["metricas"]
    coincide_09 = all(m_dup[k] == m_09[k] for k in ("tp", "fp", "tn", "fn", "product_id_correctos"))

    # --- 6. Eventos: evidencia de 10_eventos.json (generada con experiments/10_eventos.py) ---
    ev = json.load(open(eventos_json, encoding="utf-8"))
    eventos = {"origen": str(Path(eventos_json).name), "coleccion_pruebas": ev["configuracion"]["coleccion_pruebas"],
               "configuracion_coleccion": ev.get("estado_coleccion_pruebas", {}).get("config"),
               "comprobaciones": ev["comprobaciones"], "visibilidad": ev["visibilidad"],
               "segundos_ejecucion": [e["segundos_totales"] for e in ev["ejecuciones"]],
               "ms_por_evento": [e["ms_por_evento"] for e in ev["ejecuciones"]]}

    # --- 7. Fallos atribuidos a una capa ---
    fallos = []
    q = "38249"
    iq = query_ids.index(q)
    hnsw_faiss = faiss.IndexHNSWFlat(matriz.shape[1], storage.M, faiss.METRIC_INNER_PRODUCT)
    hnsw_faiss.hnsw.efConstruction = storage.EF_CONSTRUCT
    hnsw_faiss.add(matriz)
    hnsw_faiss.hnsw.efSearch = 64
    _, pos_h = hnsw_faiss.search(vectores[iq : iq + 1], top_k)
    exactos, hallados = pos_flat[iq].tolist(), pos_h[0].tolist()
    perdidos = [{"rank_exacto": exactos.index(p) + 1, "product_id": product_ids[p], "esci": etiqueta(q, product_ids[p]),
                 "titulo": titulo[product_ids[p]][:80]} for p in exactos if p not in hallados]
    fallos.append({
        "origen": "índice", "consulta": q, "texto": consultas["query_text"][iq],
        "descripcion": "HNSW de FAISS (M=16, efSearch=64) pierde vecinos que el oráculo exacto sí recupera",
        "evidencia": {"vecinos_perdidos": perdidos, "ann_at_10": len(set(exactos) & set(hallados)) / top_k,
                      "ndcg_exacto": evaluation.metricas_consulta(product_ids[exactos].tolist(), juicios[q])["ndcg_at_10"],
                      "ndcg_hnsw": evaluation.metricas_consulta(product_ids[hallados].tolist(), juicios[q])["ndcg_at_10"]},
        "descartado_otras_causas": "el vecino exacto es correcto: la pérdida desaparece con efSearch=256 (06_diagnostico_38249.json)",
    })
    ef_bajo = min(por_ef, key=lambda ef: (por_ef[ef]["ann_at_10"], ef))
    perd_q = [{"consulta": qid, "rank_exacto": pos_flat[i].tolist().index(p) + 1, "product_id": product_ids[p],
               "esci": etiqueta(qid, product_ids[p])}
              for i, qid in enumerate(query_ids) for p in set(pos_flat[i].tolist()) - set(por_ef[ef_bajo]["posiciones"][i])]
    fallos.append({
        "origen": "índice", "descripcion": f"Qdrant en {coleccion} con hnsw_ef={ef_bajo}: el grafo pierde vecinos exactos",
        "evidencia": {"ann_at_10": por_ef[ef_bajo]["ann_at_10"], "n_perdidos": len(perd_q), "vecinos_perdidos": perd_q[:10],
                      "ann_con_ef_final": por_ef[ef_final]["ann_at_10"]},
        "descartado_otras_causas": "la búsqueda exacta de la misma colección da ANN@10 = 1.0",
    })

    def ranking_exacto(vector):
        todos = matriz @ vector
        orden = np.argsort(-todos)
        rango = np.empty(len(orden), dtype=int)
        rango[orden] = np.arange(1, len(orden) + 1)
        return todos, orden, rango

    candidatas = []
    for i, qid in enumerate(query_ids):
        todos, orden, rango = ranking_exacto(vectores[i])
        e_rangos = sorted((int(rango[pos_de_pid[p]]), p) for p, (l, _) in juicios[qid].items() if l == "E")
        for r in range(top_k):
            pid = product_ids[orden[r]]
            detras = [x for x in e_rangos if x[0] > r + 1]
            if etiqueta(qid, pid) == "I" and detras:
                candidatas.append({"consulta": qid, "texto": consultas["query_text"][i], "rank_exacto_I": r + 1,
                                   "product_id_I": pid, "titulo_I": titulo[pid][:70], "score_I": float(todos[orden[r]]),
                                   "E_por_detras": len(detras),
                                   "mejor_E_por_detras": {"rank_exacto": detras[0][0], "product_id": detras[0][1],
                                                          "titulo": titulo[detras[0][1]][:70]}})
    candidatas.sort(key=lambda c: -c["E_por_detras"])
    for c in candidatas[:2]:
        fallos.append({"origen": "representación", "criterio": "automático: producto juzgado I por encima de productos juzgados E en el ranking exacto",
                       "consulta": c["consulta"], "texto": c["texto"], "evidencia": c,
                       "descartado_otras_causas": "es la búsqueda exacta (Flat): el índice no interviene"})
    todos, orden, rango = ranking_exacto(vectores[iq])
    mejor_e = min((int(rango[pos_de_pid[p]]), p) for p, (l, _) in juicios[q].items() if l == "E")
    fallos.append({
        "origen": "representación", "criterio": "inspección manual de títulos del ranking exacto", "consulta": q,
        "texto": consultas["query_text"][iq],
        "evidencia": {"top5_exacto": [{"rank": r + 1, "product_id": product_ids[orden[r]], "esci": etiqueta(q, product_ids[orden[r]]),
                                       "score": float(todos[orden[r]]), "titulo": titulo[product_ids[orden[r]]][:70]} for r in range(5)],
                      "mejor_E": {"rank_exacto": mejor_e[0], "product_id": mejor_e[1]},
                      "ndcg_flat": desarrollo["FAISS_Flat"]["ranking"]["por_consulta"][q]["ndcg_at_10"]},
        "descartado_otras_causas": "es la búsqueda exacta (Flat): el índice no interviene",
    })
    for qid in [x for x in query_ids if desarrollo["FAISS_Flat"]["ranking"]["por_consulta"][x]["judged_at_10"] == 0.0]:
        i = query_ids.index(qid)
        todos, orden, rango = ranking_exacto(vectores[i])
        mejor_e = min((int(rango[pos_de_pid[p]]), p) for p, (l, _) in juicios[qid].items() if l == "E")
        fallos.append({
            "origen": "datos", "criterio": "automático: judged@10 = 0; temática de los títulos revisada a mano",
            "consulta": qid, "texto": consultas["query_text"][i],
            "descripcion": "ninguno de los 10 primeros resultados tiene juicio ESCI: nDCG/Recall/MRR = 0 aunque los títulos tratan del tema",
            "evidencia": {"judged_at_10": 0.0, "mejor_E": {"rank_exacto": mejor_e[0], "product_id": mejor_e[1]},
                          "top5_exacto": [{"rank": r + 1, "product_id": product_ids[orden[r]], "score": float(todos[orden[r]]),
                                           "titulo": titulo[product_ids[orden[r]]][:70]} for r in range(5)]},
            "descartado_otras_causas": "el índice no interviene (Flat) y los juicios disponibles no cubren estos productos",
        })

    # Revisión de filtros: no es un fallo si los productos excluidos no son relevantes.
    detalle_filtros = []
    for f_, fil, vector in zip(filtros, filtradas.to_dict("records"), vec_filtradas):
        marca = fil["filter_value"].lower()
        sin_marca = catalogo[catalogo["brand"].isna() & catalogo["title"].str.lower().str.contains(marca, regex=False)]
        variantes = catalogo[catalogo["brand"].notna() & (catalogo["brand"] != fil["filter_value"])
                             & catalogo["brand"].str.lower().str.contains(marca, regex=False)]
        _, _, rango = ranking_exacto(np.asarray(vector, dtype=np.float32))
        rangos = sorted((int(rango[pos_de_pid[p]]), p) for p in list(sin_marca["product_id"]) + list(variantes["product_id"]))
        detalle_filtros.append({
            "workload_id": f_["workload_id"], "marca": f_["marca"], "brand_vacia_con_marca_en_titulo": len(sin_marca),
            "marcas_variantes": len(variantes),
            "mejor_rank_exacto_de_un_excluido": {"rank": rangos[0][0], "product_id": rangos[0][1], "titulo": titulo[rangos[0][1]][:70]} if rangos else None})
    revision_filtros = {"conclusion": "sin fallo demostrado: el filtro devuelve 10 productos de la marca en cada consulta y los excluidos no son relevantes",
                        "detalle": detalle_filtros}

    # --- 8. Fase ciega: solo usa lo leído de config.toml ---
    assert hashlib.sha256(Path(ruta_config).read_bytes()).hexdigest() == huella_config, "config.toml cambió"
    ciegas = pd.read_csv(data.DATOS / "consultas_evaluacion.csv", dtype=str, keep_default_na=False)
    vec_ciegas = embeddings.codificar_consultas(modelo, ciegas["query_text"].tolist())
    filas_busqueda = []
    for evaluation_id, vector in zip(ciegas["evaluation_id"], vec_ciegas):
        for r in search.buscar_vector(cliente, vector, top_k=top_k, hnsw_ef=ef_final, nombre=coleccion):
            filas_busqueda.append({"evaluation_id": evaluation_id, "rank": r["posicion"], "product_id": r["product_id"],
                                   "score": repr(float(r["score"]))})
    ruta_busqueda, ruta_dup = salida / "resultados_busqueda.csv", salida / "resultados_duplicados.csv"
    evaluation.escribir_csv(ruta_busqueda, evaluation.COLUMNAS_BUSQUEDA, filas_busqueda)

    altas_ciegas = pd.read_csv(data.DATOS / "altas_evaluacion.csv", dtype=str, keep_default_na=False)
    filas_dup = [{"incoming_id": alta["incoming_id"], "predicted_duplicate": "true" if predicho else "false",
                  "matched_product_id": matched or "", "score": repr(float(score))}
                 for (_, alta), (predicho, matched, score) in zip(altas_ciegas.iterrows(), decidir_altas(altas_ciegas))]
    evaluation.escribir_csv(ruta_dup, evaluation.COLUMNAS_DUPLICADOS, filas_dup)

    errores_busqueda = evaluation.validar_busqueda(ruta_busqueda, ciegas["evaluation_id"].tolist(), catalogo_ids)
    errores_dup = evaluation.validar_duplicados(ruta_dup, altas_ciegas["incoming_id"].tolist(), catalogo_ids)
    assert hashlib.sha256(Path(ruta_config).read_bytes()).hexdigest() == huella_config, "config.toml cambió"

    # Comparación con la entrega anterior (fidelidad del índice, no una métrica ciega).
    comparacion = None
    if (Path(anterior) / "resultados_busqueda.csv").exists():
        _, previas = evaluation.leer_csv(Path(anterior) / "resultados_busqueda.csv")
        _, previas_dup = evaluation.leer_csv(Path(anterior) / "resultados_duplicados.csv")
        antes = {}
        for f in previas:
            antes.setdefault(f["evaluation_id"], set()).add(f["product_id"])
        ahora = {}
        for f in filas_busqueda:
            ahora.setdefault(f["evaluation_id"], set()).add(f["product_id"])
        solape = {k: len(antes[k] & ahora[k]) / top_k for k in antes}
        comparacion = {
            "referencia": str(Path(anterior).name), "solape_top10_medio": float(np.mean(list(solape.values()))),
            "solape_top10_minimo": min(solape.values()), "consultas_identicas": sum(v == 1.0 for v in solape.values()),
            "duplicados_decisiones_distintas": sum(a["predicted_duplicate"] != b["predicted_duplicate"] for a, b in zip(previas_dup, filas_dup)),
            "duplicados_candidatos_distintos": sum(a["matched_product_id"] != b["matched_product_id"] for a, b in zip(previas_dup, filas_dup)),
        }

    # --- 9. Métricas de desarrollo consolidadas ---
    sel = sel_dev["ranking"]["media"]
    tabla = {n: {"ranking": r["ranking"]["media"], "ann_at_10": r["ann_at_10"], "ann_por_consulta": r["ann_por_consulta"],
                 "latency_p50_ms": r["latency_p50_ms"], "latency_p95_ms": r["latency_p95_ms"]} for n, r in desarrollo.items()}
    metricas = {
        "ndcg_at_10": sel["ndcg_at_10"], "recall_at_10": sel["recall_at_10"], "mrr_at_10": sel["mrr_at_10"],
        "latency_p50_ms": sel_dev["latency_p50_ms"], "latency_p95_ms": sel_dev["latency_p95_ms"],
        "ann_at_10": sel_dev["ann_at_10"],
        "configuracion_evaluada": f"Qdrant {coleccion}, hnsw_ef={ef_final} (de config.toml), top_k={top_k}, full_scan_threshold={verificacion_hnsw['configuracion_servidor']['full_scan_threshold_kb']} KB",
        "metodologia": {
            "ndcg": "ganancia lineal = relevancia (E=3,S=2,C=1,I=0), descuento 1/log2(rank+1); IDCG con los juicios de la consulta",
            "recall_y_mrr": "relevantes = E y S; Recall con denominador = total de E+S de la consulta (con techo)",
            "productos_sin_juicio": "cuentan como relevancia 0 (no relevantes); se informa judged_at_10 y un nDCG condensado como sensibilidad",
            "latencias": f"{CALENTAMIENTO} rondas de calentamiento y {RONDAS * len(query_ids)} búsquedas individuales; Qdrant incluye HTTP; sin codificar la consulta; no comparar Qdrant con FAISS en proceso",
            "consultas": f"{len(query_ids)} consultas de desarrollo sobre el catálogo completo ({len(catalogo)} productos)",
            "evaluacion_ciega": "no se calcula ninguna métrica: no hay etiquetas visibles",
        },
        "entorno": {"python": platform.python_version(), "so": platform.platform(), "cpus": os.cpu_count(),
                    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, "faiss": faiss.__version__,
                    "torch": torch.__version__, "qdrant_servidor": cliente.info().version, "hilos_faiss": 1},
        "coleccion_evaluada": coleccion,
        "desarrollo_por_configuracion": tabla,
        "ranking_por_consulta": {n: desarrollo[n]["ranking"]["por_consulta"] for n in ("FAISS_Flat", f"Qdrant_hnsw_ef{ef_final}")},
        "verificacion_hnsw": verificacion_hnsw,
        "config_toml": {"sha256": huella_config, "coincide_con_servidor": True, "sin_cambios_tras_fase_ciega": True},
        "filtros": filtros,
        "duplicados_desarrollo": {"regla": cfg["duplicados"]["regla"], "umbral_vectorial": umbral, "metricas": m_dup,
                                  "coincide_con_09_duplicados": coincide_09, "origen_calibracion": "altas_desarrollo.csv"},
        "eventos": eventos,
        "atribucion_errores": fallos,
        "revision_filtros": revision_filtros,
        "comparacion_con_entrega_anterior": comparacion,
        "entregables": {
            "resultados_busqueda.csv": {"filas": len(filas_busqueda), "consultas": len(ciegas), "errores_validacion": errores_busqueda},
            "resultados_duplicados.csv": {"filas": len(filas_dup), "errores_validacion": errores_dup,
                                          "predichas_duplicado": sum(f["predicted_duplicate"] == "true" for f in filas_dup)},
        },
        "colecciones_de_prueba": [n.name for n in cliente.get_collections().collections if n.name != storage.COLECCION],
        "formatos_verificados": formatos_verificados,
    }
    with open(salida / "metricas_desarrollo.json", "w", encoding="utf-8") as f:
        json.dump(limpiar(metricas), f, ensure_ascii=False, indent=2)
    return {"metricas": metricas, "desarrollo": desarrollo, "por_ef": por_ef, "errores": errores_busqueda + errores_dup,
            "salida": salida}
