"""Conexión con Qdrant, colección e índices. Nunca borra colecciones."""

import os
import time

from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from aurum_market.embeddings import DIMENSION

COLECCION = "aurum_products"
URL_POR_DEFECTO = "http://localhost:6333"
M = 16
EF_CONSTRUCT = 100
# Qdrant solo construye HNSW en segmentos que superan este tamaño (en KB). 0 desactivaría
# la indexación, así que se fija un valor pequeño distinto de 0.
INDEXING_THRESHOLD_KB = 1000
# Por debajo de este tamaño (KB) un segmento se busca por barrido completo (exacto) en
# lugar de recorrer el grafo. Con el valor por defecto (10.000 KB) los segmentos de este
# catálogo se buscaban de forma exacta y hnsw_ef no tenía efecto; con 10 KB se usa el grafo.
FULL_SCAN_THRESHOLD_KB = 10
PREFIJO_PROYECTO = "aurum_"  # solo se pueden borrar colecciones con este prefijo


class ConexionNoDisponible(RuntimeError):
    """Qdrant no responde."""


def conectar(url=None, timeout=60):
    """Crea el cliente (REST, SDK nativo) y comprueba que el servidor responde."""
    url = url or os.environ.get("QDRANT_URL", URL_POR_DEFECTO)
    cliente = QdrantClient(url=url, prefer_grpc=False, timeout=timeout)
    try:
        cliente.get_collections()
    except (ResponseHandlingException, UnexpectedResponse, OSError) as error:
        raise ConexionNoDisponible(f"No se puede conectar con Qdrant en {url}: {error}") from error
    return cliente


def configuracion_esperada():
    """Configuración de colección del proyecto (la que debe reflejar config.toml)."""
    return {
        "dimension": DIMENSION, "distancia": "Cosine", "hnsw_m": M, "hnsw_ef_construct": EF_CONSTRUCT,
        "indexing_threshold_kb": INDEXING_THRESHOLD_KB, "full_scan_threshold_kb": FULL_SCAN_THRESHOLD_KB,
    }


def configuracion_efectiva(cliente, nombre=COLECCION):
    """La misma configuración, leída del servidor."""
    config = cliente.get_collection(nombre).config
    return {
        "dimension": config.params.vectors.size, "distancia": str(config.params.vectors.distance.value),
        "hnsw_m": config.hnsw_config.m, "hnsw_ef_construct": config.hnsw_config.ef_construct,
        "indexing_threshold_kb": config.optimizer_config.indexing_threshold,
        "full_scan_threshold_kb": config.hnsw_config.full_scan_threshold,
    }


def diferencias(cliente, nombre=COLECCION, esperada=None):
    """Parámetros en los que la colección difiere de la configuración esperada."""
    esperada = esperada or configuracion_esperada()
    efectiva = configuracion_efectiva(cliente, nombre)
    return {k: (efectiva[k], v) for k, v in esperada.items() if efectiva[k] != v}


def asegurar_coleccion(cliente, nombre=COLECCION, aplicar=False):
    """Crea la colección con la configuración del proyecto o comprueba la existente.

    - Si no existe, la crea. Devuelve True.
    - Si existe y coincide, no hace nada. Devuelve False.
    - Si difiere solo en parámetros HNSW/optimizador, lanza un error, salvo que
      aplicar=True: entonces los actualiza (el servidor reindexa) sin borrar datos.
    - Dimensión o distancia distintas no se pueden cambiar: error siempre.
    """
    if not cliente.collection_exists(nombre):
        cliente.create_collection(
            collection_name=nombre,
            vectors_config=models.VectorParams(size=DIMENSION, distance=models.Distance.COSINE),
            hnsw_config=models.HnswConfigDiff(
                m=M, ef_construct=EF_CONSTRUCT, full_scan_threshold=FULL_SCAN_THRESHOLD_KB
            ),
            optimizers_config=models.OptimizersConfigDiff(indexing_threshold=INDEXING_THRESHOLD_KB),
        )
        return True

    distintas = diferencias(cliente, nombre)
    if {"dimension", "distancia"} & set(distintas):
        raise ValueError(f"'{nombre}' tiene otra dimensión o distancia y no se puede modificar: {distintas}")
    if distintas:
        if not aplicar:
            raise ValueError(f"'{nombre}' difiere de la configuración del proyecto: {distintas}")
        print(f"Aplicando configuración a '{nombre}': {distintas}")
        cliente.update_collection(
            collection_name=nombre,
            hnsw_config=models.HnswConfigDiff(
                m=M, ef_construct=EF_CONSTRUCT, full_scan_threshold=FULL_SCAN_THRESHOLD_KB
            ),
            optimizers_config=models.OptimizersConfigDiff(indexing_threshold=INDEXING_THRESHOLD_KB),
        )
    return False


def eliminar_coleccion(cliente, nombre, permitir_referencia=False):
    """Borra una colección del proyecto. Solo se llama desde el comando explícito 'limpiar'.

    Rechaza nombres ajenos al proyecto y, salvo permitir_referencia=True, la colección
    de referencia del catálogo original.
    """
    if not nombre.startswith(PREFIJO_PROYECTO):
        raise PermissionError(f"'{nombre}' no es una colección del proyecto (prefijo '{PREFIJO_PROYECTO}')")
    if nombre == COLECCION and not permitir_referencia:
        raise PermissionError(f"'{nombre}' es la colección de referencia; se necesita permitir_referencia=True")
    if not cliente.collection_exists(nombre):
        raise ValueError(f"La colección '{nombre}' no existe")
    cliente.delete_collection(nombre)


def asegurar_indice_marca(cliente, nombre=COLECCION):
    """Índice de payload keyword para 'brand' (idempotente)."""
    cliente.create_payload_index(
        collection_name=nombre,
        field_name="brand",
        field_schema=models.PayloadSchemaType.KEYWORD,
        wait=True,
    )
    esquema = cliente.get_collection(nombre).payload_schema
    if esquema["brand"].data_type != models.PayloadSchemaType.KEYWORD:
        raise ValueError(f"El índice de 'brand' no es keyword: {esquema['brand']}")


def estado(cliente, nombre=COLECCION):
    """Estado y configuración tal como los devuelve el servidor."""
    info = cliente.get_collection(nombre)
    config = info.config
    return {
        "status": str(info.status.value),
        "optimizer_status": str(info.optimizer_status),
        "points_count": info.points_count,
        "indexed_vectors_count": info.indexed_vectors_count,
        "segments_count": info.segments_count,
        "recuento_exacto": cliente.count(nombre, exact=True).count,
        "config": {
            "vectores": {"size": config.params.vectors.size, "distance": str(config.params.vectors.distance.value)},
            "hnsw": {
                "m": config.hnsw_config.m, "ef_construct": config.hnsw_config.ef_construct,
                "full_scan_threshold_kb": config.hnsw_config.full_scan_threshold,
            },
            "indexing_threshold_kb": config.optimizer_config.indexing_threshold,
        },
        "payload_schema": {k: str(v.data_type.value) for k, v in info.payload_schema.items()},
    }


def esperar_indexacion(cliente, nombre=COLECCION, timeout=180):
    """Espera a que la colección esté en estado 'green'. Falla si se agota el tiempo."""
    limite = time.monotonic() + timeout
    while True:
        actual = estado(cliente, nombre)
        if actual["status"] == "green":
            return actual
        if time.monotonic() > limite:
            raise TimeoutError(f"La colección no llegó a 'green' en {timeout} s: {actual}")
        time.sleep(1)
