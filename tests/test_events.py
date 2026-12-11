"""Eventos de catálogo: lectura, clasificación y mutaciones idempotentes."""

import csv
import hashlib

import numpy as np
import pytest

from aurum_market import data, events, ingest, search
from tests.conftest import COLECCION, record_id

CABECERA = ["sequence", "event_id", "operation", "record_id", "product_id", "title", "brand", "color",
            "locale", "text", "catalog_version", "active"]


def evento(seq, operacion, pid, **cambios):
    base = {"sequence": str(seq), "event_id": f"E{seq}", "operation": operacion, "record_id": record_id(pid),
            "product_id": pid, "title": "", "brand": "", "color": "", "locale": "es", "text": "",
            "catalog_version": "2", "active": "True" if operacion == "UPSERT" else "False"}
    return {**base, **cambios}


def escribir(ruta, filas):
    with open(ruta, "w", encoding="utf-8", newline="") as f:
        escritor = csv.DictWriter(f, fieldnames=CABECERA)
        escritor.writeheader()
        escritor.writerows(filas)
    return ruta


class ModeloFalso:
    """Sustituye al modelo: devuelve vectores normalizados que dependen del texto."""

    def __init__(self):
        self.codificados = []

    def encode(self, textos, **opciones):
        self.codificados += list(textos)
        vectores = [np.random.default_rng(int(hashlib.sha256(t.encode()).hexdigest()[:8], 16)).normal(size=384) for t in textos]
        vectores = np.array(vectores, dtype="float32")
        return vectores / np.linalg.norm(vectores, axis=1, keepdims=True)


@pytest.fixture
def eventos_pequenos(tmp_path):
    ruta = escribir(tmp_path / "e.csv", [
        evento(3, "UPSERT", "N1", title="Alta nueva", brand="Apple", text="texto alta"),          # alta
        evento(1, "UPSERT", "P1", title="P1 revisado", brand="NIKE", text="texto nuevo de p1"),    # actualización
        evento(2, "DELETE", "P2"),                                                                  # eliminación
        evento(4, "UPSERT", "P0", title="Producto 0", brand="NIKE", text="texto del producto 0"),  # mismo texto
    ])
    return events.cargar_eventos(ruta)


def estado(cliente):
    puntos, _ = cliente.scroll(COLECCION, limit=100, with_payload=True)
    return {str(p.id): p.payload for p in puntos}


def test_eventos_reales_orden_y_tipos():
    eventos = events.cargar_eventos()
    ids_catalogo = set(data.cargar_catalogo()["record_id"])
    assert len(eventos) == 24 and eventos["sequence"].is_monotonic_increasing
    tipos = [events.clasificar(e, ids_catalogo) for e in eventos.to_dict("records")]
    assert (tipos.count("alta"), tipos.count("actualizacion"), tipos.count("eliminacion")) == (8, 8, 8)
    assert eventos.loc[eventos["operation"] == "DELETE", "brand"].isna().all()


def test_cargar_eventos_ordena_por_sequence(eventos_pequenos):
    assert eventos_pequenos["sequence"].tolist() == [1, 2, 3, 4]


@pytest.mark.parametrize("filas, motivo", [
    ([evento(1, "UPSERT", "A", title="t", text="x"), evento(1, "DELETE", "B")], "repetidos"),
    ([evento(1, "RENAME", "A")], "Operaciones"),
    ([evento(1, "UPSERT", "A", title="t", text="")], "sin title o text"),
    ([evento(1, "UPSERT", "A", title="t", text="x", record_id="no-es-uuid5")], "UUIDv5"),
])
def test_validacion_de_eventos(tmp_path, filas, motivo):
    with pytest.raises(ValueError, match=motivo):
        events.cargar_eventos(escribir(tmp_path / "e.csv", filas))


def test_embeddings_solo_para_los_upsert_necesarios(eventos_pequenos, catalogo, matriz):
    modelo = ModeloFalso()
    vectores, info = events.vectores_necesarios(eventos_pequenos, catalogo, matriz, modelo)
    assert (info["codificados"], info["reutilizados"]) == (2, 1)  # P1 y N1 se codifican; P0 reutiliza
    assert sorted(modelo.codificados) == ["passage: texto alta", "passage: texto nuevo de p1"]
    assert np.array_equal(vectores[record_id("P0")], matriz[0]) and record_id("P2") not in vectores


def test_mutaciones_alta_actualizacion_y_baja(cliente_cargado, catalogo, matriz, eventos_pequenos):
    vectores, _ = events.vectores_necesarios(eventos_pequenos, catalogo, matriz, ModeloFalso())
    registro = events.aplicar_eventos(cliente_cargado, eventos_pequenos, vectores, set(catalogo["record_id"]), COLECCION)
    assert [r["tipo"] for r in registro] == ["actualizacion", "eliminacion", "alta", "actualizacion"]
    final = estado(cliente_cargado)
    assert record_id("P2") not in final                                  # baja
    assert final[record_id("N1")]["title"] == "Alta nueva"               # alta
    assert final[record_id("P1")]["title"] == "P1 revisado" and final[record_id("P1")]["catalog_version"] == 2  # actualización
    assert len(final) == len(catalogo)                                   # -1 baja +1 alta


def test_visibilidad_por_id_y_por_busqueda(cliente_cargado, catalogo, matriz, eventos_pequenos):
    vectores, _ = events.vectores_necesarios(eventos_pequenos, catalogo, matriz, ModeloFalso())
    events.aplicar_eventos(cliente_cargado, eventos_pequenos, vectores, set(catalogo["record_id"]), COLECCION)
    assert events.esperar_visible(lambda: bool(cliente_cargado.retrieve(COLECCION, ids=[record_id("N1")])))["visible"]
    top = search.buscar_vector(cliente_cargado, vectores[record_id("N1")], top_k=1, nombre=COLECCION)
    assert top[0]["product_id"] == "N1"
    borrado = search.buscar_vector(cliente_cargado, matriz[2], top_k=6, nombre=COLECCION)
    assert "P2" not in {r["product_id"] for r in borrado}
    assert not events.esperar_visible(lambda: False, timeout=0.1, intervalo=0.02)["visible"]


def test_idempotencia_al_repetir_los_eventos(cliente_cargado, catalogo, matriz, eventos_pequenos):
    vectores, _ = events.vectores_necesarios(eventos_pequenos, catalogo, matriz, ModeloFalso())
    estados = []
    for _ in range(2):
        events.aplicar_eventos(cliente_cargado, eventos_pequenos, vectores, set(catalogo["record_id"]), COLECCION)
        estados.append(estado(cliente_cargado))
    assert estados[0] == estados[1]
    assert ingest.verificar_recuento(cliente_cargado, len(catalogo), COLECCION) == len(catalogo)


def test_restablecer_base_borra_solo_puntos_ajenos(cliente_cargado, catalogo, matriz, eventos_pequenos):
    vectores, _ = events.vectores_necesarios(eventos_pequenos, catalogo, matriz, ModeloFalso())
    events.aplicar_eventos(cliente_cargado, eventos_pequenos, vectores, set(catalogo["record_id"]), COLECCION)
    resumen = events.restablecer_base(cliente_cargado, catalogo, matriz, COLECCION)
    assert resumen["puntos_ajenos_borrados"] == 1  # el alta N1
    assert set(estado(cliente_cargado)) == set(catalogo["record_id"])
    assert estado(cliente_cargado)[record_id("P1")]["title"] == "Producto 1"  # vuelve a la base
