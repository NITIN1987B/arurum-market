"""Métricas con ejemplos de resultado conocido."""

import pytest

from aurum_market import duplicates, evaluation

JUICIOS = {"a": ("E", 3), "b": ("S", 2), "c": ("I", 0), "d": ("C", 1)}


def test_ranking_perfecto():
    m = evaluation.metricas_consulta(["a", "b", "d", "c"], JUICIOS)
    assert m["ndcg_at_10"] == pytest.approx(1.0)
    assert m["recall_at_10"] == pytest.approx(1.0) and m["mrr_at_10"] == pytest.approx(1.0)


def test_ejemplo_conocido_con_irrelevante_primero():
    # DCG = 0 + 3/log2(3) + 2/log2(4) = 2.89279 ; IDCG = 3 + 2/log2(3) + 1/log2(4) = 4.76186
    m = evaluation.metricas_consulta(["c", "a", "b"], JUICIOS)
    assert m["ndcg_at_10"] == pytest.approx(0.60750, abs=1e-4)
    assert m["recall_at_10"] == pytest.approx(1.0)   # E y S recuperados: a y b
    assert m["mrr_at_10"] == pytest.approx(0.5)      # primer E/S en el puesto 2
    assert m["judged_at_10"] == pytest.approx(0.3)


def test_productos_sin_juicio_cuentan_como_cero():
    # relevancias [0, 3, 0, 2] -> DCG = 3/log2(3) + 2/log2(5) = 2.75414
    m = evaluation.metricas_consulta(["x", "a", "y", "b"], JUICIOS)
    assert m["ndcg_at_10"] == pytest.approx(0.57837, abs=1e-4)
    assert m["judged_at_10"] == pytest.approx(0.2)
    assert m["ndcg_condensado"] == pytest.approx(0.89499, abs=1e-4)  # sin los no juzgados: [3, 2]


def test_complemento_no_cuenta_como_relevante():
    m = evaluation.metricas_consulta(["d", "c"], JUICIOS)
    assert m["recall_at_10"] == 0.0 and m["mrr_at_10"] == 0.0 and m["ndcg_at_10"] > 0


def test_techo_de_recall_con_mas_de_diez_relevantes():
    juicios = {f"p{i}": ("E", 3) for i in range(12)}
    m = evaluation.metricas_consulta([f"p{i}" for i in range(10)], juicios)
    assert m["recall_at_10"] == pytest.approx(10 / 12) and m["techo_recall"] == pytest.approx(10 / 12)


def test_sin_resultados_relevantes():
    m = evaluation.metricas_consulta(["x", "y"], JUICIOS)
    assert (m["ndcg_at_10"], m["recall_at_10"], m["mrr_at_10"]) == (0.0, 0.0, 0.0)


def test_media_por_consulta():
    r = evaluation.evaluar_ranking({"q1": ["a", "b"], "q2": ["x"]}, {"q1": JUICIOS, "q2": JUICIOS})
    assert r["media"]["mrr_at_10"] == pytest.approx(0.5) and r["por_consulta"]["q2"]["ndcg_at_10"] == 0.0


def test_juicios_con_mapeo_esci_incoherente(tmp_path):
    ruta = tmp_path / "j.csv"
    ruta.write_text("query_id,product_id,esci_label,relevance\n1,a,E,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="incoherente"):
        evaluation.cargar_juicios(ruta)


def test_juicios_reales_cumplen_el_mapeo():
    juicios = evaluation.cargar_juicios(evaluation.__file__.replace("src/aurum_market/evaluation.py", "datos/relevancias_desarrollo.csv"))
    assert len(juicios) == 8 and sum(len(v) for v in juicios.values()) == 248


def test_ann_at_k_y_percentiles():
    assert evaluation.ann_at_k([[1, 2, 3], [4, 5, 6]], [[1, 2, 9], [4, 5, 6]], k=3) == pytest.approx([2 / 3, 1.0])
    p50, p95 = evaluation.percentiles(list(range(1, 101)))
    assert (p50, p95) == (pytest.approx(50.5), pytest.approx(95.05))


def test_metricas_de_duplicados_con_confusion_conocida():
    casos = [{"es_duplicado": True, "referencia": "r1"}, {"es_duplicado": True, "referencia": "r2"},
             {"es_duplicado": True, "referencia": "r3"}, {"es_duplicado": False, "referencia": None},
             {"es_duplicado": False, "referencia": None}, {"es_duplicado": False, "referencia": None}]
    decisiones = [(True, "r1", 0.95), (True, "otro", 0.94), (False, None, 0.80), (True, "x", 0.93),
                  (False, None, 0.7), (False, None, 0.6)]
    m = duplicates.metricas(casos, decisiones)
    assert (m["tp"], m["fp"], m["tn"], m["fn"]) == (2, 1, 2, 1)
    assert m["precision"] == pytest.approx(2 / 3) and m["recall"] == pytest.approx(2 / 3) and m["f1"] == pytest.approx(2 / 3)
    assert m["acierto_product_id"] == pytest.approx(1 / 3)


def candidato(pid, score, brand_ok=True, lex=0.5):
    return {"product_id": pid, "score": score, "marca_compatible": brand_ok, "lexica": lex}


def test_reglas_de_decision():
    candidatos = [candidato("A", 0.95, brand_ok=False, lex=0.1), candidato("B", 0.93, True, 0.6), candidato("C", 0.5)]
    assert duplicates.decidir(candidatos, "solo_similitud", 0.9) == (True, "A", 0.95)
    assert duplicates.decidir(candidatos, "similitud_marca", 0.9) == (True, "B", 0.93)         # salta la marca distinta
    assert duplicates.decidir(candidatos, "similitud_lexica", 0.9, 0.3) == (True, "B", 0.93)   # salta la léxica baja
    assert duplicates.decidir(candidatos, "solo_similitud", 0.99) == (False, None, 0.95)       # negativo: score del primero


def test_marca_ausente_no_penaliza_y_similitud_lexica():
    assert duplicates.marca_compatible("", "NIKE") and duplicates.marca_compatible("Adidas", None)
    assert duplicates.marca_compatible("nike", "NIKE") and not duplicates.marca_compatible("Adidas", "NIKE")
    assert duplicates.similitud_lexica("Zapatillas Nike negras", "nike zapatillas negras blancas") == pytest.approx(0.75)
    assert duplicates.similitud_lexica("Camiseta ÁÉÍ", "camiseta aei") == pytest.approx(1.0)
