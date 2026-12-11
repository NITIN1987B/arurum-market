"""Formato e integridad de los CSV y del JSON de métricas; coherencia de config.toml."""

import json

import pandas as pd
import pytest

from aurum_market import config, data, evaluation, storage

CATALOGO = {f"P{i}" for i in range(50)}
EVALS = ["Q1", "Q2"]
ALTAS = ["A1", "A2"]


def busqueda_valida():
    return [{"evaluation_id": q, "rank": r, "product_id": f"P{r + 10 * i}", "score": repr(1 - r / 100)}
            for i, q in enumerate(EVALS) for r in range(1, 11)]


def duplicados_validos():
    return [{"incoming_id": "A1", "predicted_duplicate": "true", "matched_product_id": "P1", "score": "0.95"},
            {"incoming_id": "A2", "predicted_duplicate": "false", "matched_product_id": "", "score": "0.5"}]


def validar_b(tmp_path, filas, columnas=evaluation.COLUMNAS_BUSQUEDA):
    ruta = tmp_path / "b.csv"
    evaluation.escribir_csv(ruta, columnas, filas)
    return evaluation.validar_busqueda(ruta, EVALS, CATALOGO)


def validar_d(tmp_path, filas, columnas=evaluation.COLUMNAS_DUPLICADOS):
    ruta = tmp_path / "d.csv"
    evaluation.escribir_csv(ruta, columnas, filas)
    return evaluation.validar_duplicados(ruta, ALTAS, CATALOGO)


def test_csv_busqueda_valido(tmp_path):
    assert validar_b(tmp_path, busqueda_valida()) == []


def test_csv_duplicados_valido(tmp_path):
    assert validar_d(tmp_path, duplicados_validos()) == []


def modifica(filas, indice, **cambios):
    filas = [dict(f) for f in filas]
    filas[indice].update(cambios)
    return filas


@pytest.mark.parametrize("filas", [
    busqueda_valida()[:-1],                                          # faltan resultados
    modifica(busqueda_valida(), 1, product_id="P1"),                 # product_id repetido en la consulta
    modifica(busqueda_valida(), 0, product_id="NO_EXISTE"),          # fuera del catálogo
    modifica(busqueda_valida(), 0, rank=2),                          # rank repetido
    modifica(busqueda_valida(), 0, score="abc"),                     # score no numérico
    modifica(busqueda_valida(), 0, evaluation_id="OTRA"),            # consulta desconocida
])
def test_csv_busqueda_invalido_se_detecta(tmp_path, filas):
    assert validar_b(tmp_path, filas)


def test_csv_busqueda_cabecera_incorrecta(tmp_path):
    filas = [{k: v for k, v in f.items() if k != "score"} for f in busqueda_valida()]
    assert validar_b(tmp_path, filas, ["evaluation_id", "rank", "product_id"])


@pytest.mark.parametrize("filas", [
    modifica(duplicados_validos(), 0, predicted_duplicate="True"),   # mayúsculas
    modifica(duplicados_validos(), 0, matched_product_id=""),        # positivo sin candidato
    modifica(duplicados_validos(), 1, matched_product_id="P2"),      # negativo con candidato
    modifica(duplicados_validos(), 0, matched_product_id="NO_EXISTE"),
    modifica(duplicados_validos(), 0, incoming_id="A2"),             # incoming_id repetido
    duplicados_validos()[:1],                                        # falta una alta
])
def test_csv_duplicados_invalido_se_detecta(tmp_path, filas):
    assert validar_d(tmp_path, filas)


def test_entregables_reales_son_validos():
    catalogo = set(data.cargar_catalogo()["product_id"])
    ciegas = pd.read_csv(data.DATOS / "consultas_evaluacion.csv", dtype=str)["evaluation_id"].tolist()
    altas = pd.read_csv(data.DATOS / "altas_evaluacion.csv", dtype=str)["incoming_id"].tolist()
    assert evaluation.validar_busqueda(data.RAIZ / "resultados/resultados_busqueda.csv", ciegas, catalogo) == []
    assert evaluation.validar_duplicados(data.RAIZ / "resultados/resultados_duplicados.csv", altas, catalogo) == []
    assert len(ciegas) == 12 and len(altas) == 14


def test_formatos_leidos_del_readme_coinciden_con_los_del_codigo():
    formatos = evaluation.leer_formatos_readme(data.DATOS / "README_DATOS.md")
    assert formatos["resultados_busqueda.csv"] == evaluation.COLUMNAS_BUSQUEDA
    assert formatos["resultados_duplicados.csv"] == evaluation.COLUMNAS_DUPLICADOS


def test_metricas_desarrollo_json():
    metricas = json.load(open(data.RAIZ / "resultados/metricas_desarrollo.json", encoding="utf-8"))
    for clave in ("ndcg_at_10", "recall_at_10", "mrr_at_10", "latency_p50_ms", "latency_p95_ms"):
        assert isinstance(metricas[clave], float) and metricas[clave] >= 0
    assert metricas["ndcg_at_10"] <= 1 and metricas["recall_at_10"] <= 1 and metricas["mrr_at_10"] <= 1
    assert metricas["latency_p50_ms"] <= metricas["latency_p95_ms"]
    assert metricas["verificacion_hnsw"]["grafo_activo"] is True and metricas["ann_at_10"] == 1.0
    assert metricas["config_toml"]["coincide_con_servidor"] is True
    assert metricas["entregables"]["resultados_busqueda.csv"]["filas"] == 120


def test_config_toml_coincide_con_las_constantes_del_codigo():
    cfg = config.cargar()
    assert config.esperada_desde_config(cfg) == storage.configuracion_esperada()
    assert (cfg["busqueda"]["hnsw_ef"], cfg["busqueda"]["top_k"]) == (128, 10)
    assert cfg["qdrant"]["full_scan_threshold_kb"] == 10 and cfg["qdrant"]["hnsw_m"] == 16


def test_config_toml_sin_cambios_respecto_a_la_evaluacion():
    import hashlib
    metricas = json.load(open(data.RAIZ / "resultados/metricas_desarrollo.json", encoding="utf-8"))
    assert hashlib.sha256(config.CONFIG.read_bytes()).hexdigest() == metricas["config_toml"]["sha256"]


def test_diferencias_de_configuracion_en_modo_local(cliente):
    # la colección de prueba tiene los valores por defecto del servidor: debe detectar las diferencias
    assert set(storage.diferencias(cliente, "aurum_test")) == {"full_scan_threshold_kb", "indexing_threshold_kb"}


def test_limpiar_rechaza_nombres_ajenos_y_la_referencia(cliente):
    with pytest.raises(PermissionError):
        storage.eliminar_coleccion(cliente, "otra_cosa")
    with pytest.raises(PermissionError):
        storage.eliminar_coleccion(cliente, storage.COLECCION)
    with pytest.raises(ValueError):
        storage.eliminar_coleccion(cliente, "aurum_inexistente")
    storage.eliminar_coleccion(cliente, "aurum_test")
    assert not cliente.collection_exists("aurum_test")
