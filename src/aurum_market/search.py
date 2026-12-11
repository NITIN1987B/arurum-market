"""Búsqueda semántica en Qdrant, con filtro de marca nativo."""

from qdrant_client import models
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from aurum_market import embeddings
from aurum_market.storage import COLECCION, ConexionNoDisponible


class ColeccionNoExiste(RuntimeError):
    """La colección no existe en el servidor."""


class ColeccionVacia(RuntimeError):
    """La colección existe pero no tiene puntos."""


def buscar_vector(
    cliente, vector, top_k=10, marca=None, hnsw_ef=None, exacta=False,
    con_payload=True, comprobar=True, nombre=COLECCION,
):
    """Busca los top_k productos más próximos a un vector ya codificado.

    - marca: filtro por igualdad exacta sobre 'brand', ejecutado por Qdrant dentro
      de la propia consulta.
    - hnsw_ef / exacta: parámetros de búsqueda (exacta=True ignora el índice HNSW).
    - comprobar=False omite las comprobaciones previas (para medir latencias).
    - Devuelve una lista de dicts; vacía si el filtro no encuentra productos.
      'score' es la similitud coseno (mayor es mejor).
    """
    try:
        if comprobar:
            if not cliente.collection_exists(nombre):
                raise ColeccionNoExiste(f"La colección '{nombre}' no existe")
            if cliente.count(nombre, exact=False).count == 0:
                raise ColeccionVacia(f"La colección '{nombre}' está vacía")

        filtro = None
        if marca is not None:
            filtro = models.Filter(
                must=[models.FieldCondition(key="brand", match=models.MatchValue(value=marca))]
            )
        payload = models.PayloadSelectorExclude(exclude=["text"]) if con_payload else False
        respuesta = cliente.query_points(
            collection_name=nombre,
            query=[float(x) for x in vector],
            query_filter=filtro,
            limit=top_k,
            search_params=models.SearchParams(hnsw_ef=hnsw_ef, exact=exacta),
            with_payload=payload,
        )
    except (ResponseHandlingException, OSError) as error:
        raise ConexionNoDisponible(f"Qdrant no responde: {error}") from error
    except UnexpectedResponse as error:
        if error.status_code == 404:
            raise ColeccionNoExiste(f"La colección '{nombre}' no existe") from error
        raise

    resultados = []
    for posicion, punto in enumerate(respuesta.points, start=1):
        datos = punto.payload or {}
        resultados.append({
            "posicion": posicion,
            "record_id": str(punto.id),
            "product_id": datos.get("product_id"),
            "title": datos.get("title"),
            "brand": datos.get("brand"),
            "color": datos.get("color"),
            "locale": datos.get("locale"),
            "score": punto.score,
        })
    return resultados


def buscar(cliente, modelo, texto, **opciones):
    """Codifica el texto con el prefijo 'query: ' y busca (ver buscar_vector)."""
    vector = embeddings.codificar_consultas(modelo, [texto])[0]
    return buscar_vector(cliente, vector, **opciones)
