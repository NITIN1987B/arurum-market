"""Aplica los 24 eventos del catálogo dos veces sobre una colección de pruebas independiente."""

import csv
import gzip
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from aurum_market import data, embeddings, events, search, storage

RAIZ = Path(__file__).resolve().parent.parent
SALIDA = RAIZ / "resultados" / "10_eventos.json"
PRUEBAS = events.COLECCION_EVENTOS
MUESTRA_SIN_CAMBIOS = 300
SECUENCIAS_VISIBILIDAD = {1: "actualizacion", 9: "eliminacion", 17: "alta"}

catalogo = data.cargar_catalogo()
matriz, _ = embeddings.obtener_embeddings(catalogo, solo_cache=True)  # no regenera
matriz = np.ascontiguousarray(matriz, dtype=np.float32)
modelo = embeddings.cargar_modelo()
cliente = storage.conectar()
eventos = events.cargar_eventos()
ids_catalogo = set(catalogo["record_id"])
posicion = {rid: i for i, rid in enumerate(catalogo["record_id"])}
comprobaciones = {}


# ---------- Estado esperado, calculado de forma independiente (CSV crudos + dict) ----------
def leer_csv(ruta):
    abrir = gzip.open if str(ruta).endswith(".gz") else open
    with abrir(ruta, "rt", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def payload_crudo(fila):
    """Payload esperado a partir de una fila cruda del CSV."""
    return {
        "record_id": fila["record_id"].strip(), "product_id": fila["product_id"].strip(),
        "title": fila["title"].strip(), "brand": fila["brand"].strip() or None,
        "color": fila["color"].strip() or None, "locale": fila["locale"].strip() or None,
        "text": fila["text"].strip(), "catalog_version": int(fila["catalog_version"]),
        "active": fila["active"].strip() == "True",
    }


esperado = {f["record_id"]: payload_crudo(f) for f in leer_csv(data.CATALOGO_COMPLETO)}
for ev in sorted(leer_csv(events.EVENTOS), key=lambda e: int(e["sequence"])):
    if ev["operation"] == "UPSERT":
        esperado[ev["record_id"]] = payload_crudo(ev)
    else:
        esperado.pop(ev["record_id"], None)
subidos = [e["record_id"] for e in eventos.to_dict("records") if e["operation"] == "UPSERT"]
borrados = [e["record_id"] for e in eventos.to_dict("records") if e["operation"] == "DELETE"]
afectados = subidos + borrados
tipos = [events.clasificar(e, ids_catalogo) for e in eventos.to_dict("records")]
print(f"Eventos: {len(eventos)} ({tipos.count('alta')} altas, {tipos.count('actualizacion')} actualizaciones, "
      f"{tipos.count('eliminacion')} eliminaciones). Estado esperado: {len(esperado)} productos")

# ---------- Foto de la colección original (debe quedar intacta) ----------
def foto_original():
    puntos = cliente.retrieve(storage.COLECCION, ids=afectados, with_payload=True)
    return {
        "recuento": cliente.count(storage.COLECCION, exact=True).count,
        "afectados": {str(p.id): p.payload for p in puntos},
    }


original_antes = foto_original()

# ---------- Colección de pruebas: copia del catálogo ----------
creada = storage.asegurar_coleccion(cliente, PRUEBAS, aplicar=True)
storage.asegurar_indice_marca(cliente, PRUEBAS)
inicio = time.perf_counter()
base = events.restablecer_base(cliente, catalogo, matriz, PRUEBAS)
base["segundos_totales"] = time.perf_counter() - inicio
base["recuento_exacto"] = cliente.count(PRUEBAS, exact=True).count
assert base["recuento_exacto"] == len(catalogo), "la copia base no tiene 15.000 puntos"
print(f"Colección {PRUEBAS}: {'creada' if creada else 'ya existía'}, base restablecida: {base}")

# ---------- Embeddings solo para los UPSERT necesarios ----------
vectores, info_emb = events.vectores_necesarios(eventos, catalogo, matriz, modelo)
print("Embeddings:", info_emb)

# ---------- Visibilidad: situación previa y comprobaciones tras cada evento ----------
filas = {e["sequence"]: e for e in eventos.to_dict("records")}


def en_busqueda(vector, rid, con_payload=False):
    """(posición 1..10 o None, payload) de un record_id en el top 10 de una búsqueda."""
    for r in search.buscar_vector(cliente, vector, top_k=10, con_payload=con_payload, comprobar=False, nombre=PRUEBAS):
        if r["record_id"] == rid:
            return r["posicion"], r
    return None, None


def vector_consulta(texto):
    return embeddings.codificar_consultas(modelo, [texto])[0]


antes = {
    "alta_por_id": bool(cliente.retrieve(PRUEBAS, ids=[filas[17]["record_id"]])),
    "alta_en_busqueda": en_busqueda(vector_consulta(filas[17]["title"]), filas[17]["record_id"])[0],
    "actualizacion_titulo": cliente.retrieve(PRUEBAS, ids=[filas[1]["record_id"]], with_payload=True)[0].payload["title"],
    "eliminacion_por_id": bool(cliente.retrieve(PRUEBAS, ids=[filas[9]["record_id"]])),
    "eliminacion_posicion_con_su_vector": en_busqueda(matriz[posicion[filas[9]["record_id"]]], filas[9]["record_id"])[0],
}
visibilidad = {}


def medir_visibilidad(evento, tipo):
    """Tras aplicar un evento, mide cuándo se observa por ID y por búsqueda vectorial."""
    if evento["sequence"] not in SECUENCIAS_VISIBILIDAD:
        return
    rid = evento["record_id"]
    if tipo == "eliminacion":
        vector = matriz[posicion[rid]]  # su propio vector: antes de borrar salía primero
        por_id = events.esperar_visible(lambda: not cliente.retrieve(PRUEBAS, ids=[rid]))
        por_busqueda = events.esperar_visible(lambda: en_busqueda(vector, rid)[0] is None)
    else:
        vector = vector_consulta(evento["title"])
        if tipo == "alta":
            por_id = events.esperar_visible(lambda: bool(cliente.retrieve(PRUEBAS, ids=[rid])))
        else:
            por_id = events.esperar_visible(
                lambda: cliente.retrieve(PRUEBAS, ids=[rid], with_payload=True)[0].payload["title"] == evento["title"]
            )
        por_busqueda = events.esperar_visible(
            lambda: (en_busqueda(vector, rid, True)[1] or {}).get("title") == evento["title"]
        )
    por_busqueda["posicion_en_top10"] = en_busqueda(vector, rid)[0]
    visibilidad[tipo] = {"sequence": evento["sequence"], "record_id": rid, "por_id": por_id, "por_busqueda": por_busqueda}


# ---------- Ejecución 1 y 2 ----------
def leer_estado():
    """Payload de todos los puntos de la colección de pruebas (scroll)."""
    estado, desde = {}, None
    while True:
        puntos, desde = cliente.scroll(PRUEBAS, limit=1000, offset=desde, with_payload=True, with_vectors=False)
        estado.update({str(p.id): p.payload for p in puntos})
        if desde is None:
            return estado


def huella(estado):
    return hashlib.sha256(json.dumps(estado, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def vectores_afectados():
    puntos = cliente.retrieve(PRUEBAS, ids=subidos, with_vectors=True)
    return {str(p.id): np.array(p.vector, dtype=np.float32) for p in puntos}


ejecuciones = []
estados, vectores_tras = [], []
for numero in (1, 2):
    inicio = time.perf_counter()
    registro = events.aplicar_eventos(
        cliente, eventos, vectores, ids_catalogo, PRUEBAS, despues=medir_visibilidad if numero == 1 else None
    )
    total = time.perf_counter() - inicio
    estado = leer_estado()
    estados.append(estado)
    vectores_tras.append(vectores_afectados())
    ms = [r["ms"] for r in registro]
    ejecuciones.append({
        "ejecucion": numero, "segundos_totales": total,
        "ms_por_evento": {"min": min(ms), "mediana": float(np.median(ms)), "max": max(ms)},
        "recuento_exacto": cliente.count(PRUEBAS, exact=True).count,
        "huella_payloads": huella(estado), "eventos": registro,
    })
    print(f"Ejecución {numero}: {total:.2f} s, recuento {ejecuciones[-1]['recuento_exacto']}, "
          f"eventos {min(ms):.1f}-{max(ms):.1f} ms")

# ---------- Verificaciones ----------
final = estados[1]
comprobaciones["idempotencia_payloads"] = ejecuciones[0]["huella_payloads"] == ejecuciones[1]["huella_payloads"]
comprobaciones["idempotencia_vectores"] = all(
    np.array_equal(vectores_tras[0][r], vectores_tras[1][r]) for r in subidos
)
comprobaciones["recuento_esperado"] = [e["recuento_exacto"] for e in ejecuciones] == [len(esperado)] * 2
comprobaciones["ids_iguales_al_esperado"] = set(final) == set(esperado)
comprobaciones["borrados_ausentes"] = not any(r in final for r in borrados)
comprobaciones["altas_presentes"] = all(r in final for r in subidos if r not in ids_catalogo)
diferentes = [r for r in esperado if final.get(r) != esperado[r]]
comprobaciones["metadatos_iguales_al_esperado"] = not diferentes
comprobaciones["metadatos_distintos"] = diferentes[:5]

# Vectores afectados: se comparan con embeddings recalculados del texto final esperado.
independientes = embeddings.codificar_pasajes(modelo, [esperado[r]["text"] for r in subidos])
dif_afectados = max(float(np.abs(vectores_tras[1][r] - v).max()) for r, v in zip(subidos, independientes))
comprobaciones["vectores_afectados_max_dif"] = dif_afectados
comprobaciones["vectores_afectados_ok"] = dif_afectados < 1e-4

# Vectores no afectados: muestra aleatoria comparada con la caché.
sin_cambios = [r for r in catalogo["record_id"] if r not in set(afectados)]
muestra = list(np.random.default_rng(0).choice(sin_cambios, MUESTRA_SIN_CAMBIOS, replace=False))
puntos = cliente.retrieve(PRUEBAS, ids=muestra, with_vectors=True)
dif_resto = max(float(np.abs(np.array(p.vector, dtype=np.float32) - matriz[posicion[str(p.id)]]).max()) for p in puntos)
comprobaciones["vectores_sin_cambios"] = {"muestra": len(puntos), "max_dif": dif_resto, "ok": len(puntos) == MUESTRA_SIN_CAMBIOS and dif_resto < 1e-4}

# La colección original no ha cambiado.
original_despues = foto_original()
comprobaciones["coleccion_original_intacta"] = original_antes == original_despues
comprobaciones["coleccion_original_recuento"] = original_despues["recuento"]
estado_pruebas = storage.estado(cliente, PRUEBAS)

# ---------- Guardar y mostrar ----------
resultado = {
    "configuracion": {
        "coleccion_pruebas": PRUEBAS, "coleccion_original": storage.COLECCION, "eventos": len(eventos),
        "altas": tipos.count("alta"), "actualizaciones": tipos.count("actualizacion"),
        "eliminaciones": tipos.count("eliminacion"), "wait": True,
        "clasificacion": "alta/actualización según exista el record_id en el catálogo original",
        "estado_esperado": "calculado con CSV crudos y un diccionario, sin usar events.py ni data.py",
    },
    "base": base, "embeddings_eventos": info_emb, "visibilidad_antes": antes, "visibilidad": visibilidad,
    "ejecuciones": ejecuciones, "comprobaciones": comprobaciones, "estado_coleccion_pruebas": estado_pruebas,
}
SALIDA.parent.mkdir(exist_ok=True)
with open(SALIDA, "w", encoding="utf-8") as f:
    json.dump(resultado, f, ensure_ascii=False, indent=2, default=float)

print("\nVisibilidad (antes):", json.dumps(antes))
for tipo, v in visibilidad.items():
    print(f"{tipo} (seq {v['sequence']}): por ID {v['por_id']['visible']} en {v['por_id']['ms']:.1f} ms "
          f"({v['por_id']['intentos']} intento/s); búsqueda {v['por_busqueda']['visible']} en "
          f"{v['por_busqueda']['ms']:.1f} ms, posición {v['por_busqueda']['posicion_en_top10']}")
print("\nComprobaciones:")
for nombre, valor in comprobaciones.items():
    print(f"  {nombre}: {valor}")
print(f"\nGuardado en {SALIDA.relative_to(RAIZ)}")
fallos = [n for n, v in comprobaciones.items()
          if (v is False) or (isinstance(v, dict) and v.get("ok") is False)]
if fallos:
    raise SystemExit(f"COMPROBACIONES FALLIDAS: {fallos}")
