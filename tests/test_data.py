"""IDs y saneamiento de datos."""

import csv
import uuid

import pandas as pd
import pytest

from aurum_market import data
from tests.conftest import record_id

CABECERA = data.COLUMNAS


def escribir(ruta, filas):
    with open(ruta, "w", encoding="utf-8", newline="") as f:
        escritor = csv.DictWriter(f, fieldnames=CABECERA)
        escritor.writeheader()
        escritor.writerows(filas)
    return ruta


def fila(pid="A1", **cambios):
    base = {"record_id": record_id(pid), "product_id": pid, "title": "Titulo", "brand": "Marca", "color": "rojo",
            "locale": "es", "text": "texto", "catalog_version": "1", "active": "True"}
    return {**base, **cambios}


def test_catalogo_completo_ids_y_recuento():
    catalogo = data.cargar_catalogo()
    assert len(catalogo) == data.recuento_esperado() == 15000
    assert catalogo["record_id"].is_unique and catalogo["product_id"].is_unique
    assert (catalogo["record_id"] == catalogo["product_id"].map(lambda p: str(uuid.uuid5(data.NAMESPACE, p)))).all()
    assert catalogo["active"].dtype == bool and catalogo["catalog_version"].dtype.kind == "i"


def test_catalogo_completo_ausentes_son_none_no_nan_ni_cadena():
    catalogo = data.cargar_catalogo()
    assert catalogo["brand"].isna().sum() == 658 and catalogo["color"].isna().sum() == 5609
    assert not (catalogo[["brand", "color", "locale"]] == "").any().any()
    assert not catalogo[["title", "text"]].isna().any().any()


def test_saneamiento_vacios_y_espacios(tmp_path):
    ruta = escribir(tmp_path / "c.csv", [fila("A1", brand="  ", color=" rojo "), fila("A2", brand="nan")])
    catalogo = data.cargar_catalogo(ruta, esperados=2)
    assert pd.isna(catalogo.loc[0, "brand"]) and catalogo.loc[0, "color"] == "rojo"
    assert catalogo.loc[1, "brand"] == "nan"  # la cadena literal no se convierte


@pytest.mark.parametrize("filas, motivo", [
    ([fila("A1"), fila("A1")], "repetidos"),
    ([fila("A1", record_id=str(uuid.uuid4()))], "UUIDv5"),
    ([fila("A1", title="")], "vacíos"),
    ([fila("A1", text="  ")], "vacíos"),
    ([fila("A1", active="yes")], "active"),
])
def test_validaciones_de_ids_y_campos(tmp_path, filas, motivo):
    with pytest.raises(ValueError, match=motivo):
        data.cargar_catalogo(escribir(tmp_path / "c.csv", filas), esperados=len(filas))


def test_recuento_inesperado(tmp_path):
    with pytest.raises(ValueError, match="esperaban"):
        data.cargar_catalogo(escribir(tmp_path / "c.csv", [fila("A1")]), esperados=2)
