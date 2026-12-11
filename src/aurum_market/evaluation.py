"""Métricas de ranking, fidelidad ANN, latencia y validación de los entregables."""

import csv
import math
import re

import numpy as np

# Mapeo ESCI -> ganancia (enunciado). Es fijo en todos los experimentos.
GANANCIA = {"E": 3, "S": 2, "C": 1, "I": 0}
RELEVANTES = {"E", "S"}  # para Recall@10 y MRR@10

COLUMNAS_BUSQUEDA = ["evaluation_id", "rank", "product_id", "score"]
COLUMNAS_DUPLICADOS = ["incoming_id", "predicted_duplicate", "matched_product_id", "score"]


def cargar_juicios(ruta):
    """{query_id: {product_id: (etiqueta, relevancia)}}; valida el mapeo ESCI."""
    juicios = {}
    with open(ruta, encoding="utf-8", newline="") as f:
        for fila in csv.DictReader(f):
            etiqueta, relevancia = fila["esci_label"], int(fila["relevance"])
            if GANANCIA[etiqueta] != relevancia:
                raise ValueError(f"Relevancia incoherente con ESCI: {fila}")
            juicios.setdefault(fila["query_id"], {})[fila["product_id"]] = (etiqueta, relevancia)
    return juicios


def _dcg(relevancias):
    return sum(r / math.log2(i + 2) for i, r in enumerate(relevancias))


def metricas_consulta(product_ids, juicios, k=10):
    """nDCG@k, Recall@k, MRR@k y cobertura de juicios de un ranking.

    Productos sin juicio: cuentan como relevancia 0 (no relevantes). También se
    calcula un nDCG condensado (sin ellos) solo como sensibilidad.
    Recall: el denominador es el total de E+S de la consulta (tiene un techo si hay
    más de k relevantes).
    """
    top = list(product_ids)[:k]
    relevancias = [juicios[p][1] if p in juicios else 0 for p in top]
    ideal = sorted((r for _, r in juicios.values()), reverse=True)[:k]
    idcg = _dcg(ideal)
    condensado = [juicios[p][1] for p in top if p in juicios]

    relevantes_total = sum(1 for etiqueta, _ in juicios.values() if etiqueta in RELEVANTES)
    aciertos = [i for i, p in enumerate(top) if p in juicios and juicios[p][0] in RELEVANTES]
    return {
        "ndcg_at_10": _dcg(relevancias) / idcg if idcg else 0.0,
        "ndcg_condensado": _dcg(condensado) / idcg if idcg else 0.0,
        "recall_at_10": len(aciertos) / relevantes_total if relevantes_total else 0.0,
        "mrr_at_10": 1 / (aciertos[0] + 1) if aciertos else 0.0,
        "judged_at_10": sum(p in juicios for p in top) / k,
        "techo_recall": min(k, relevantes_total) / relevantes_total if relevantes_total else 0.0,
        "relevantes_total": relevantes_total,
    }


def evaluar_ranking(ranking_por_consulta, juicios, k=10):
    """Métricas por consulta y media. ranking_por_consulta: {query_id: [product_id]}."""
    por_consulta = {q: metricas_consulta(ids, juicios[q], k) for q, ids in ranking_por_consulta.items()}
    claves = ["ndcg_at_10", "ndcg_condensado", "recall_at_10", "mrr_at_10", "judged_at_10", "techo_recall"]
    media = {c: float(np.mean([m[c] for m in por_consulta.values()])) for c in claves}
    return {"media": media, "por_consulta": por_consulta}


def ann_at_k(ids, ids_oraculo, k=10):
    """Fracción de los k vecinos exactos que devuelve el índice (por consulta)."""
    return [len(set(a[:k]) & set(b[:k])) / k for a, b in zip(ids, ids_oraculo)]


def percentiles(tiempos_ms):
    return float(np.percentile(tiempos_ms, 50)), float(np.percentile(tiempos_ms, 95))


def leer_formatos_readme(ruta):
    """Columnas (o claves) de cada entregable, leídas de README_DATOS.md."""
    texto = open(ruta, encoding="utf-8").read()
    formatos = {}
    for nombre, cuerpo in re.findall(r"###\s+`([\w.]+)`\n(.*?)(?=\n##|\Z)", texto, re.S):
        columnas = re.findall(r"^\|\s*`(\w+)`\s*\|", cuerpo, re.M)
        formatos[nombre] = columnas or re.findall(r"`(\w+)`", cuerpo)
    return formatos


def escribir_csv(ruta, columnas, filas):
    with open(ruta, "w", encoding="utf-8", newline="") as f:
        escritor = csv.DictWriter(f, fieldnames=columnas)
        escritor.writeheader()
        escritor.writerows(filas)


def leer_csv(ruta):
    with open(ruta, encoding="utf-8", newline="") as f:
        lector = csv.DictReader(f)
        return lector.fieldnames, list(lector)


def validar_busqueda(ruta, evaluation_ids, product_ids_catalogo, top_k=10):
    """Errores de formato de resultados_busqueda.csv (lista vacía si todo es correcto)."""
    columnas, filas = leer_csv(ruta)
    errores = []
    if columnas != COLUMNAS_BUSQUEDA:
        return [f"columnas {columnas}"]  # sin las columnas esperadas no se puede validar el resto
    if len(filas) != len(evaluation_ids) * top_k:
        errores.append(f"{len(filas)} filas, se esperaban {len(evaluation_ids) * top_k}")
    por_consulta = {}
    for fila in filas:
        por_consulta.setdefault(fila["evaluation_id"], []).append(fila)
    if set(por_consulta) != set(evaluation_ids):
        errores.append("los evaluation_id no coinciden con consultas_evaluacion.csv")
    for q, grupo in por_consulta.items():
        if [f["rank"] for f in grupo] != [str(i) for i in range(1, top_k + 1)]:
            errores.append(f"{q}: posiciones no son 1..{top_k}")
        ids = [f["product_id"] for f in grupo]
        if len(set(ids)) != top_k:
            errores.append(f"{q}: product_id repetidos")
        if not set(ids) <= product_ids_catalogo:
            errores.append(f"{q}: product_id fuera del catálogo")
        try:
            scores = [float(f["score"]) for f in grupo]
        except ValueError:
            errores.append(f"{q}: score no numérico")
            continue
        if not all(math.isfinite(s) for s in scores):
            errores.append(f"{q}: scores no finitos")
        if any(a < b for a, b in zip(scores, scores[1:])):
            errores.append(f"{q}: scores no decrecientes")
    return errores


def validar_duplicados(ruta, incoming_ids, product_ids_catalogo):
    """Errores de formato de resultados_duplicados.csv (lista vacía si todo es correcto)."""
    columnas, filas = leer_csv(ruta)
    errores = []
    if columnas != COLUMNAS_DUPLICADOS:
        return [f"columnas {columnas}"]
    if [f["incoming_id"] for f in filas] != list(incoming_ids):
        errores.append("los incoming_id no coinciden con altas_evaluacion.csv")
    for f in filas:
        if f["predicted_duplicate"] not in ("true", "false"):
            errores.append(f"{f['incoming_id']}: predicted_duplicate={f['predicted_duplicate']!r}")
        positivo = f["predicted_duplicate"] == "true"
        if positivo != bool(f["matched_product_id"]):
            errores.append(f"{f['incoming_id']}: candidato inconsistente con la decisión")
        if positivo and f["matched_product_id"] not in product_ids_catalogo:
            errores.append(f"{f['incoming_id']}: candidato fuera del catálogo")
        try:
            finito = math.isfinite(float(f["score"]))
        except ValueError:
            finito = False
        if not finito:
            errores.append(f"{f['incoming_id']}: score no numérico o no finito")
    return errores
