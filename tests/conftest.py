"""Fixtures comunes: catálogo pequeño con IDs válidos y Qdrant en memoria (sin servidor)."""

import uuid

import numpy as np
import pandas as pd
import pytest
from qdrant_client import QdrantClient, models

from aurum_market import data

COLECCION = "aurum_test"
MARCAS = ["NIKE", "NIKE", "Apple", None, "Apple", "SAMSUNG"]


def record_id(product_id):
    return str(uuid.uuid5(data.NAMESPACE, product_id))


@pytest.fixture
def catalogo():
    """Catálogo de 6 productos; el cuarto no tiene marca (None)."""
    filas = [{"record_id": record_id(f"P{i}"), "product_id": f"P{i}", "title": f"Producto {i}", "brand": marca,
              "color": None if i % 2 else "negro", "locale": "es", "text": f"texto del producto {i}",
              "catalog_version": 1, "active": True} for i, marca in enumerate(MARCAS)]
    return pd.DataFrame(filas)


@pytest.fixture
def matriz():
    """Embeddings normalizados y reproducibles (384 dimensiones)."""
    m = np.random.default_rng(0).normal(size=(len(MARCAS), 384)).astype("float32")
    return m / np.linalg.norm(m, axis=1, keepdims=True)


@pytest.fixture
def cliente():
    """Colección vacía en el modo local de Qdrant (no hace falta servidor)."""
    c = QdrantClient(":memory:")
    c.create_collection(COLECCION, vectors_config=models.VectorParams(size=384, distance=models.Distance.COSINE))
    return c


@pytest.fixture
def cliente_cargado(cliente, catalogo, matriz):
    from aurum_market import ingest

    ingest.ingestar(cliente, catalogo, matriz, COLECCION)
    return cliente
