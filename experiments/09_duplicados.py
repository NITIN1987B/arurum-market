"""Calibra la regla de duplicados con altas_desarrollo.csv (Qdrant genera los candidatos)."""

import json
from pathlib import Path

import pandas as pd

from aurum_market import data, duplicates, embeddings, storage

RAIZ = Path(__file__).resolve().parent.parent
SALIDA = RAIZ / "resultados" / "09_duplicados.json"

# Solo desarrollo. altas_evaluacion.csv NO se lee en este experimento.
altas = pd.read_csv(data.DATOS / "altas_desarrollo.csv", dtype=str, keep_default_na=False)
modelo = embeddings.cargar_modelo()
cliente = storage.conectar()


def construir_casos(vectores):
    """Consulta a Qdrant los 5 candidatos de cada alta (sin insertarla en el catálogo)."""
    casos = []
    for (_, alta), vector in zip(altas.iterrows(), vectores):
        casos.append({
            "incoming_id": alta["incoming_id"],
            "es_duplicado": alta["is_duplicate"] == "True",
            "referencia": alta["reference_product_id"] or None,
            "candidatos": duplicates.buscar_candidatos(cliente, vector, alta),
        })
    return casos


def evaluar_reglas(casos):
    """Calibra cada regla y devuelve sus umbrales, métricas, decisiones y errores."""
    resultados = {}
    for regla in duplicates.REGLAS:
        mejor = duplicates.calibrar(casos, regla)
        errores = []
        for caso, (predicho, product_id, score) in zip(casos, mejor["decisiones"]):
            if predicho and not caso["es_duplicado"]:
                tipo = "falso_positivo"
            elif not predicho and caso["es_duplicado"]:
                tipo = "falso_negativo"
            elif predicho and product_id != caso["referencia"]:
                tipo = "product_id_incorrecto"
            else:
                continue
            errores.append({"incoming_id": caso["incoming_id"], "tipo": tipo, "predicho": product_id,
                            "referencia": caso["referencia"], "score": score})
        resultados[regla] = {
            "condiciones": duplicates.REGLAS[regla],
            "umbral_vectorial": mejor["umbral"], "umbral_lexico": mejor["umbral_lexico"],
            "margen_vectorial": mejor["margen_vectorial"], "metricas": mejor["metricas"],
            "decisiones": [
                {"incoming_id": c["incoming_id"], "predicho_duplicado": d[0], "product_id": d[1], "score": d[2]}
                for c, d in zip(casos, mejor["decisiones"])
            ],
            "errores": errores,
        }
    return resultados


# --- Prefijos E5: las altas se codifican como 'passage: ' porque el catálogo está
# indexado con 'passage: ' (ficha frente a ficha, misma representación) ---
textos = altas["text"].tolist()
casos = construir_casos(embeddings.codificar_pasajes(modelo, textos))
reglas = evaluar_reglas(casos)

# Sensibilidad (no se usa para elegir): altas con 'query: ' contra el índice 'passage: '.
casos_query = construir_casos(embeddings.codificar_consultas(modelo, textos))
sensibilidad = {r: v["metricas"] for r, v in evaluar_reglas(casos_query).items()}

# --- Selección: F1, acierto del product_id, margen del umbral y, a igualdad, la más simple ---
def clave(item):
    nombre, r = item
    m = r["metricas"]
    condiciones = sum(duplicates.REGLAS[nombre].values())
    return (m["f1"], m["acierto_product_id"], round(r["margen_vectorial"], 4), -condiciones)


elegida, datos_elegida = max(reglas.items(), key=clave)
m = datos_elegida["metricas"]
positivos = [c["candidatos"][0]["score"] for c in casos if c["es_duplicado"]]
negativos = [c["candidatos"][0]["score"] for c in casos if not c["es_duplicado"]]
posicion_referencia = [
    next((i for i, c in enumerate(caso["candidatos"], 1) if c["product_id"] == caso["referencia"]), None)
    for caso in casos if caso["es_duplicado"]
]
seleccion = {
    "regla": elegida,
    "criterio": "mayor F1, luego acierto del product_id, luego mayor margen del umbral y, a igualdad, la regla más simple",
    "umbral_vectorial": datos_elegida["umbral_vectorial"],
    "umbral_lexico": datos_elegida["umbral_lexico"],
    "justificacion": (
        f"F1={m['f1']:.3f} (P={m['precision']:.3f}, R={m['recall']:.3f}), "
        f"{m['product_id_correctos']}/{m['tp'] + m['fn']} product_id correctos. "
        f"El score del primer candidato separa los casos: duplicados {min(positivos):.4f}..{max(positivos):.4f}, "
        f"no duplicados {min(negativos):.4f}..{max(negativos):.4f}."
    ),
    "advertencias": [
        "Solo 14 casos de desarrollo (7 duplicados y 7 no duplicados): el umbral es una estimación, no una garantía.",
        "Los 7 no duplicados son productos sintéticos sin parecido cercano en el catálogo; no hay casos 'casi duplicados'.",
    ],
}

resultado = {
    "configuracion": {
        "modelo": embeddings.MODELO, "prefijo_catalogo_indexado": embeddings.PREFIJO_PASAJE,
        "prefijo_altas": embeddings.PREFIJO_PASAJE, "prefijo_sensibilidad": embeddings.PREFIJO_CONSULTA,
        "texto_codificado": "columna 'text' de la alta (mismo formato que el catálogo)",
        "coleccion": storage.COLECCION, "candidatos_por_alta": duplicates.TOP_CANDIDATOS,
        "score": "similitud coseno de Qdrant (mayor es más parecido)",
        "similitud_lexica": "Jaccard de palabras del título (minúsculas, sin tildes)",
        "marca": "una marca ausente en la alta o en el candidato no penaliza",
        "datos": "altas_desarrollo.csv (altas_evaluacion.csv no se ha usado)",
        "altas_insertadas_en_catalogo": False,
    },
    "seleccion": seleccion,
    "reglas": reglas,
    "sensibilidad_prefijo_query": sensibilidad,
    "candidatos": [
        {"incoming_id": c["incoming_id"], "es_duplicado": c["es_duplicado"], "referencia": c["referencia"],
         "candidatos": [{k: x[k] for k in ("posicion", "product_id", "title", "brand", "score", "lexica", "marca_compatible")}
                        for x in c["candidatos"]]}
        for c in casos
    ],
    "posicion_referencia_en_candidatos": posicion_referencia,
}
SALIDA.parent.mkdir(exist_ok=True)
with open(SALIDA, "w", encoding="utf-8") as f:
    json.dump(resultado, f, ensure_ascii=False, indent=2)

print("| Regla | Umbral | Umbral léxico | TP | FP | TN | FN | Precision | Recall | F1 | ID correcto |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for nombre, r in reglas.items():
    k = r["metricas"]
    print(
        f"| {nombre}{' ★' if nombre == elegida else ''} | {r['umbral_vectorial']:.4f} | {r['umbral_lexico']:.1f} "
        f"| {k['tp']} | {k['fp']} | {k['tn']} | {k['fn']} | {k['precision']:.3f} | {k['recall']:.3f} "
        f"| {k['f1']:.3f} | {k['product_id_correctos']}/{k['tp'] + k['fn']} |"
    )
print("\nSelección:", seleccion["regla"], "-", seleccion["justificacion"])
print("Posición de la referencia entre los 5 candidatos:", posicion_referencia)
print("Errores (regla elegida):", datos_elegida["errores"])
print("Sensibilidad prefijo query (F1 por regla):", {r: round(v["f1"], 3) for r, v in sensibilidad.items()})
print(f"Guardado en {SALIDA.relative_to(RAIZ)}")
