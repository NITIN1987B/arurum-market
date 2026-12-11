"""Eventos de catálogo (UPSERT/DELETE): lectura, vectores necesarios y aplicación en Qdrant."""

import time
import uuid

import numpy as np
import pandas as pd
from qdrant_client import models

from aurum_market import data, embeddings, ingest

EVENTOS = data.DATOS / "eventos_catalogo.csv"
COLECCION_EVENTOS = "aurum_products_eventos"  # copia de pruebas; la colección original no se toca
OPERACIONES = ("UPSERT", "DELETE")


def cargar_eventos(ruta=EVENTOS):
    """Lee, valida y sanea los eventos, ordenados por sequence.

    Mismo saneamiento que el catálogo: metadatos opcionales vacíos -> None.
    """
    eventos = pd.read_csv(ruta, dtype=str, keep_default_na=False)
    for columna in eventos.columns:
        eventos[columna] = eventos[columna].str.strip()

    eventos["sequence"] = eventos["sequence"].astype(int)
    if eventos["sequence"].duplicated().any():
        raise ValueError("Hay valores de sequence repetidos")
    if not eventos["operation"].isin(OPERACIONES).all():
        raise ValueError(f"Operaciones distintas de {OPERACIONES}")
    esperado = eventos["product_id"].map(lambda p: str(uuid.uuid5(data.NAMESPACE, p)))
    if (esperado != eventos["record_id"]).any():
        raise ValueError("Hay record_id que no cumplen UUIDv5(product_id)")
    subidas = eventos["operation"] == "UPSERT"
    if (eventos.loc[subidas, ["title", "text"]] == "").any().any():
        raise ValueError("Hay UPSERT sin title o text")
    if not eventos["active"].isin(["True", "False"]).all():
        raise ValueError("'active' contiene valores distintos de True/False")

    eventos["active"] = eventos["active"] == "True"
    eventos["catalog_version"] = eventos["catalog_version"].astype(int)
    for columna in data.OPCIONALES:
        eventos[columna] = eventos[columna].where(eventos[columna] != "", None)
    return eventos.sort_values("sequence").reset_index(drop=True)


def clasificar(evento, ids_catalogo):
    """'alta', 'actualizacion' o 'eliminacion' respecto al catálogo original."""
    if evento["operation"] == "DELETE":
        return "eliminacion"
    return "actualizacion" if evento["record_id"] in ids_catalogo else "alta"


def vectores_necesarios(eventos, catalogo, matriz, modelo):
    """Vector de cada UPSERT, generando embeddings solo donde hace falta.

    Se codifica una alta o una actualización cuyo texto cambia; si el texto es igual
    al del catálogo se reutiliza el vector de la caché. Los DELETE no necesitan vector.
    """
    posicion = {rid: i for i, rid in enumerate(catalogo["record_id"])}
    textos_catalogo = catalogo["text"].tolist()
    vectores, a_codificar = {}, []
    for evento in eventos.to_dict("records"):
        if evento["operation"] != "UPSERT":
            continue
        i = posicion.get(evento["record_id"])
        if i is not None and textos_catalogo[i] == evento["text"]:
            vectores[evento["record_id"]] = matriz[i]
        else:
            a_codificar.append(evento)

    inicio = time.perf_counter()
    if a_codificar:
        nuevos = embeddings.codificar_pasajes(modelo, [e["text"] for e in a_codificar])
        for evento, vector in zip(a_codificar, nuevos):
            vectores[evento["record_id"]] = np.asarray(vector, dtype=np.float32)
    return vectores, {
        "codificados": len(a_codificar),
        "reutilizados": len(vectores) - len(a_codificar),
        "segundos": time.perf_counter() - inicio,
    }


def aplicar_evento(cliente, evento, vectores, nombre=COLECCION_EVENTOS):
    """Aplica un evento con wait=True. Repetirlo deja el mismo estado."""
    inicio = time.perf_counter()
    if evento["operation"] == "UPSERT":
        punto = models.PointStruct(
            id=evento["record_id"],
            vector=vectores[evento["record_id"]].tolist(),
            payload=ingest.construir_payload(evento),
        )
        cliente.upsert(collection_name=nombre, points=[punto], wait=True)
    else:
        cliente.delete(
            collection_name=nombre,
            points_selector=models.PointIdsList(points=[evento["record_id"]]),
            wait=True,
        )
    return (time.perf_counter() - inicio) * 1000


def aplicar_eventos(cliente, eventos, vectores, ids_catalogo, nombre=COLECCION_EVENTOS, despues=None):
    """Aplica todos los eventos por orden de sequence. 'despues(evento, tipo)' es opcional."""
    registro = []
    for evento in eventos.to_dict("records"):
        tipo = clasificar(evento, ids_catalogo)
        ms = aplicar_evento(cliente, evento, vectores, nombre)
        registro.append({
            "sequence": evento["sequence"], "event_id": evento["event_id"], "operation": evento["operation"],
            "tipo": tipo, "record_id": evento["record_id"], "product_id": evento["product_id"], "ms": ms,
        })
        if despues is not None:
            despues(evento, tipo)
    return registro


def listar_ids(cliente, nombre):
    """Todos los IDs de punto de una colección (por scroll)."""
    ids, desde = [], None
    while True:
        puntos, desde = cliente.scroll(nombre, limit=1000, offset=desde, with_payload=False, with_vectors=False)
        ids += [str(p.id) for p in puntos]
        if desde is None:
            return ids


def restablecer_base(cliente, catalogo, matriz, nombre=COLECCION_EVENTOS):
    """Deja la colección de pruebas igual que el catálogo original.

    Reescribe los 15.000 puntos (upsert) y borra solo los puntos que no pertenecen al
    catálogo (las altas de ejecuciones anteriores). Nunca borra la colección.
    """
    resumen = ingest.ingestar(cliente, catalogo, matriz, nombre)
    base = set(catalogo["record_id"])
    ajenos = [i for i in listar_ids(cliente, nombre) if i not in base]
    if ajenos:
        cliente.delete(collection_name=nombre, points_selector=models.PointIdsList(points=ajenos), wait=True)
    resumen["puntos_ajenos_borrados"] = len(ajenos)
    return resumen


def esperar_visible(condicion, timeout=10.0, intervalo=0.05):
    """Repite una comprobación hasta que se cumple. Devuelve intentos y ms hasta verla."""
    inicio = time.perf_counter()
    intentos = 0
    while True:
        intentos += 1
        if condicion():
            return {"visible": True, "intentos": intentos, "ms": (time.perf_counter() - inicio) * 1000}
        if time.perf_counter() - inicio > timeout:
            return {"visible": False, "intentos": intentos, "ms": (time.perf_counter() - inicio) * 1000}
        time.sleep(intervalo)
