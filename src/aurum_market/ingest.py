"""Ingesta idempotente del catálogo en Qdrant."""

import time

import pandas as pd
from qdrant_client import models

from aurum_market import data, embeddings, storage

LOTE = 256


def construir_payload(fila):
    """Payload con los metadatos originales y tipos nativos (NaN -> None)."""
    return {
        columna: None if pd.isna(valor) else valor
        for columna, valor in (
            ("record_id", fila["record_id"]),
            ("product_id", fila["product_id"]),
            ("title", fila["title"]),
            ("brand", fila["brand"]),
            ("color", fila["color"]),
            ("locale", fila["locale"]),
            ("text", fila["text"]),
            ("catalog_version", None if pd.isna(fila["catalog_version"]) else int(fila["catalog_version"])),
            ("active", bool(fila["active"])),
        )
    }


def ingestar(cliente, catalogo, matriz, nombre=storage.COLECCION, lote=LOTE):
    """Sube el catálogo por lotes con upsert (el ID es record_id: repetirlo no duplica)."""
    if len(catalogo) != len(matriz):
        raise ValueError("El catálogo y la matriz de embeddings no tienen el mismo tamaño")
    filas = catalogo.to_dict("records")
    inicio = time.perf_counter()
    lotes = 0
    for desde in range(0, len(filas), lote):
        puntos = [
            models.PointStruct(
                id=fila["record_id"],
                vector=matriz[desde + i].tolist(),
                payload=construir_payload(fila),
            )
            for i, fila in enumerate(filas[desde : desde + lote])
        ]
        cliente.upsert(collection_name=nombre, points=puntos, wait=True)
        lotes += 1
    return {"puntos": len(filas), "lotes": lotes, "segundos": time.perf_counter() - inicio}


def verificar_recuento(cliente, esperado, nombre=storage.COLECCION):
    """Recuento exacto de puntos; lanza un error si no coincide."""
    recuento = cliente.count(nombre, exact=True).count
    if recuento != esperado:
        raise ValueError(f"Se esperaban {esperado} puntos y hay {recuento}")
    return recuento


def verificar_payload_nulo(cliente, catalogo, nombre=storage.COLECCION):
    """Un producto sin marca debe quedar con brand=None (no NaN ni 'nan')."""
    sin_marca = catalogo[catalogo["brand"].isna()].iloc[0]
    punto = cliente.retrieve(nombre, ids=[sin_marca["record_id"]], with_payload=True)[0]
    if punto.payload["brand"] is not None:
        raise ValueError(f"brand ausente guardado como {punto.payload['brand']!r}")
    return sin_marca["product_id"]


def main():
    """Ingesta única reutilizando la caché de embeddings (nunca regenera)."""
    catalogo = data.cargar_catalogo()
    matriz, info = embeddings.obtener_embeddings(catalogo, solo_cache=True)
    cliente = storage.conectar()
    creada = storage.asegurar_coleccion(cliente)
    storage.asegurar_indice_marca(cliente)
    print(f"Colección {storage.COLECCION}: {'creada' if creada else 'ya existía'}")
    resumen = ingestar(cliente, catalogo, matriz)
    print(f"Ingesta: {resumen}")
    print(f"Recuento exacto: {verificar_recuento(cliente, len(catalogo))}")
    print(f"Estado: {storage.esperar_indexacion(cliente)['status']}")


if __name__ == "__main__":
    main()
