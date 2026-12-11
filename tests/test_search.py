"""Búsqueda con filtro de marca y gestión de errores."""

import pytest
from qdrant_client import QdrantClient, models

from aurum_market import search, storage
from tests.conftest import COLECCION


def test_filtro_de_marca_solo_devuelve_esa_marca(cliente_cargado, matriz):
    resultados = search.buscar_vector(cliente_cargado, matriz[0], top_k=10, marca="Apple", nombre=COLECCION)
    assert len(resultados) == 2 and {r["brand"] for r in resultados} == {"Apple"}


def test_el_filtro_forma_parte_de_la_consulta(cliente_cargado, matriz):
    # sin filtro, el más parecido a su propio vector es NIKE; con filtro Apple nunca aparece
    sin = search.buscar_vector(cliente_cargado, matriz[0], top_k=1, nombre=COLECCION)[0]
    con = search.buscar_vector(cliente_cargado, matriz[0], top_k=1, marca="Apple", nombre=COLECCION)[0]
    assert sin["brand"] == "NIKE" and con["brand"] == "Apple"


def test_filtro_sin_resultados_devuelve_lista_vacia(cliente_cargado, matriz):
    assert search.buscar_vector(cliente_cargado, matriz[0], marca="MarcaInexistente", nombre=COLECCION) == []
    assert search.buscar_vector(cliente_cargado, matriz[0], marca="apple", nombre=COLECCION) == []  # igualdad exacta


def test_formato_de_resultados_y_top_k(cliente_cargado, matriz):
    resultados = search.buscar_vector(cliente_cargado, matriz[1], top_k=3, nombre=COLECCION)
    assert len(resultados) == 3
    assert [r["posicion"] for r in resultados] == [1, 2, 3]
    assert set(resultados[0]) == {"posicion", "record_id", "product_id", "title", "brand", "color", "locale", "score"}
    scores = [r["score"] for r in resultados]
    assert scores == sorted(scores, reverse=True) and resultados[0]["product_id"] == "P1"


def test_coleccion_vacia(cliente, matriz):
    with pytest.raises(search.ColeccionVacia):
        search.buscar_vector(cliente, matriz[0], nombre=COLECCION)


def test_coleccion_inexistente(cliente, matriz):
    with pytest.raises(search.ColeccionNoExiste):
        search.buscar_vector(cliente, matriz[0], nombre="aurum_no_existe")


def test_conexion_no_disponible(matriz):
    with pytest.raises(storage.ConexionNoDisponible):
        storage.conectar("http://localhost:6399", timeout=2)
    cliente = QdrantClient(url="http://localhost:6399", timeout=2)
    with pytest.raises(storage.ConexionNoDisponible):
        search.buscar_vector(cliente, matriz[0], nombre=COLECCION)
