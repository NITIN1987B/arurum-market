"""Payload, batching e idempotencia de la ingesta."""

import numpy as np
import pandas as pd
import pytest

from aurum_market import ingest
from tests.conftest import COLECCION, record_id


class ClienteFalso:
    """Registra las llamadas a upsert."""

    def __init__(self):
        self.llamadas = []

    def upsert(self, collection_name, points, wait):
        self.llamadas.append({"coleccion": collection_name, "n": len(points), "wait": wait})


def catalogo_grande(n):
    return pd.DataFrame([{"record_id": record_id(f"X{i}"), "product_id": f"X{i}", "title": "t", "brand": None,
                          "color": None, "locale": "es", "text": "x", "catalog_version": 1, "active": True}
                         for i in range(n)])


def test_batching_en_lotes_de_256_con_wait():
    cliente = ClienteFalso()
    resumen = ingest.ingestar(cliente, catalogo_grande(600), np.zeros((600, 384), dtype="float32"), "aurum_x")
    assert [c["n"] for c in cliente.llamadas] == [256, 256, 88]
    assert all(c["wait"] is True and c["coleccion"] == "aurum_x" for c in cliente.llamadas)
    assert resumen["puntos"] == 600 and resumen["lotes"] == 3


def test_tamano_distinto_entre_catalogo_y_matriz():
    with pytest.raises(ValueError):
        ingest.ingestar(ClienteFalso(), catalogo_grande(3), np.zeros((2, 384), dtype="float32"))


def test_payload_conserva_metadatos_y_convierte_ausentes(catalogo):
    payload = ingest.construir_payload(catalogo.iloc[3].to_dict())  # producto sin marca
    assert payload["brand"] is None and payload["product_id"] == "P3"
    assert set(payload) == {"record_id", "product_id", "title", "brand", "color", "locale", "text", "catalog_version", "active"}
    assert isinstance(payload["catalog_version"], int) and isinstance(payload["active"], bool)
    assert ingest.construir_payload({**catalogo.iloc[0].to_dict(), "brand": float("nan")})["brand"] is None


def test_idempotencia_repetir_la_ingesta_no_aumenta_el_recuento(cliente, catalogo, matriz):
    for _ in range(2):
        ingest.ingestar(cliente, catalogo, matriz, COLECCION)
        assert ingest.verificar_recuento(cliente, len(catalogo), COLECCION) == len(catalogo)
    ids = {str(p.id) for p in cliente.retrieve(COLECCION, ids=catalogo["record_id"].tolist())}
    assert ids == set(catalogo["record_id"])  # el ID del punto es record_id


def test_verificar_recuento_falla_si_no_coincide(cliente_cargado):
    with pytest.raises(ValueError, match="esperaban"):
        ingest.verificar_recuento(cliente_cargado, 99, COLECCION)


def test_marca_ausente_queda_null_en_qdrant(cliente_cargado, catalogo):
    assert ingest.verificar_payload_nulo(cliente_cargado, catalogo, COLECCION) == "P3"
