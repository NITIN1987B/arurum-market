"""CLI de Aurum Market: ingesta, búsqueda, duplicados, eventos, evaluación y limpieza."""

import argparse
import sys

import pandas as pd

from aurum_market import config, data, duplicates, embeddings, events, evaluation, ingest, pipeline, search, storage


def _predeterminados():
    cfg = config.cargar()
    return cfg, cfg["qdrant"]["coleccion"]


def _embeddings_catalogo(catalogo):
    """Embeddings desde la caché; si no es válida (entorno limpio), se generan con el modelo."""
    try:
        return embeddings.obtener_embeddings(catalogo, solo_cache=True)[0], None
    except RuntimeError as error:
        print(f"{error}. Se genera con el modelo.")
        modelo = embeddings.cargar_modelo()
        return embeddings.obtener_embeddings(catalogo, modelo)[0], modelo


def _tabla(resultados):
    for r in resultados:
        print(f"{r['posicion']:2d}. {r['product_id']:<14} {r['score']:.4f}  {str(r['brand']):<18} {r['title'][:70]}")


def cmd_ingesta(args):
    cfg, por_defecto = _predeterminados()
    nombre = args.coleccion or por_defecto
    catalogo = data.cargar_catalogo()
    matriz, _ = _embeddings_catalogo(catalogo)
    cliente = storage.conectar()
    creada = storage.asegurar_coleccion(cliente, nombre, aplicar=True)
    storage.asegurar_indice_marca(cliente, nombre)
    print(f"Colección {nombre}: {'creada' if creada else 'ya existía'}")
    resumen = ingest.ingestar(cliente, catalogo, matriz, nombre)
    recuento = ingest.verificar_recuento(cliente, len(catalogo), nombre)
    estado = storage.esperar_indexacion(cliente, nombre, timeout=args.timeout)
    distintas = config.verificar_coleccion(cliente, cfg, nombre)
    print(f"Ingesta: {resumen['puntos']} puntos en {resumen['lotes']} lotes, {resumen['segundos']:.1f} s")
    print(f"Recuento exacto: {recuento}; estado: {estado['status']}; "
          f"vectores indexados: {estado['indexed_vectors_count']}/{estado['points_count']}")
    print("Configuración efectiva igual a config.toml:", "sí" if not distintas else f"NO {distintas}")
    return 0 if not distintas else 1


def cmd_buscar(args, marca=None):
    cfg, por_defecto = _predeterminados()
    cliente = storage.conectar()
    modelo = embeddings.cargar_modelo()
    resultados = search.buscar(
        cliente, modelo, args.texto, top_k=args.top_k or cfg["busqueda"]["top_k"], marca=marca,
        hnsw_ef=args.hnsw_ef or cfg["busqueda"]["hnsw_ef"], nombre=args.coleccion or por_defecto,
    )
    if not resultados:
        print("Sin resultados" + (f" para la marca '{marca}'" if marca else ""))
        return 0
    _tabla(resultados)
    return 0


def cmd_buscar_filtrada(args):
    return cmd_buscar(args, marca=args.marca)


def cmd_duplicados(args):
    cfg, por_defecto = _predeterminados()
    nombre = args.coleccion or por_defecto
    cliente = storage.conectar()
    modelo = embeddings.cargar_modelo()
    if args.csv:
        altas = pd.read_csv(args.csv, dtype=str, keep_default_na=False)
    elif args.titulo:
        marca, color = args.marca or "", args.color or ""
        texto = args.texto or f"{args.titulo}. Marca: {marca}. Color: {color}."
        altas = pd.DataFrame([{"incoming_id": "CLI", "title": args.titulo, "brand": marca, "color": color, "text": texto}])
    else:
        raise ValueError("Indica --titulo o --csv")
    vectores = embeddings.codificar_pasajes(modelo, altas["text"].tolist())
    for (_, alta), vector in zip(altas.iterrows(), vectores):
        candidatos = duplicates.buscar_candidatos(
            cliente, vector, alta, k=cfg["duplicados"]["candidatos"], hnsw_ef=cfg["busqueda"]["hnsw_ef"], nombre=nombre)
        predicho, product_id, score = duplicates.decidir(
            candidatos, cfg["duplicados"]["regla"], cfg["duplicados"]["umbral_vectorial"])
        veredicto = f"DUPLICADO de {product_id}" if predicho else "no duplicado"
        print(f"{alta['incoming_id']}: {veredicto} (score {score:.4f}, umbral {cfg['duplicados']['umbral_vectorial']})")
    return 0


def cmd_eventos(args):
    cfg, por_defecto = _predeterminados()
    nombre = args.coleccion or cfg["eventos"]["coleccion"]
    if nombre == por_defecto:
        raise PermissionError("Los eventos no se aplican a la colección de referencia; usa otra colección")
    catalogo = data.cargar_catalogo()
    matriz, modelo = _embeddings_catalogo(catalogo)
    modelo = modelo or embeddings.cargar_modelo()
    cliente = storage.conectar()
    eventos = events.cargar_eventos()
    ids_catalogo = set(catalogo["record_id"])

    creada = storage.asegurar_coleccion(cliente, nombre, aplicar=True)
    storage.asegurar_indice_marca(cliente, nombre)
    base = events.restablecer_base(cliente, catalogo, matriz, nombre)
    print(f"Colección {nombre}: {'creada' if creada else 'ya existía'}; base restablecida "
          f"({base['puntos']} puntos, {base['puntos_ajenos_borrados']} ajenos borrados)")
    vectores, info = events.vectores_necesarios(eventos, catalogo, matriz, modelo)
    print(f"Embeddings de eventos: {info['codificados']} generados, {info['reutilizados']} reutilizados")

    estados = []
    for numero in (1, 2):
        registro = events.aplicar_eventos(cliente, eventos, vectores, ids_catalogo, nombre)
        estados.append(sorted(events.listar_ids(cliente, nombre)))
        tipos = [r["tipo"] for r in registro]
        print(f"Ejecución {numero}: {len(registro)} eventos ({tipos.count('alta')} altas, "
              f"{tipos.count('actualizacion')} actualizaciones, {tipos.count('eliminacion')} eliminaciones), "
              f"recuento {ingest.verificar_recuento(cliente, len(catalogo) - tipos.count('eliminacion') + tipos.count('alta'), nombre)}")
    borrados = eventos.loc[eventos["operation"] == "DELETE", "record_id"].tolist()
    altas = [r for r in eventos.loc[eventos["operation"] == "UPSERT", "record_id"] if r not in ids_catalogo]
    estado = set(estados[1])
    comprobaciones = {
        "idempotente (mismos IDs tras 2 ejecuciones)": estados[0] == estados[1],
        "bajas ausentes": not any(r in estado for r in borrados),
        "altas presentes": all(r in estado for r in altas),
    }
    for texto, ok in comprobaciones.items():
        print(f"  {texto}: {'OK' if ok else 'FALLO'}")
    return 0 if all(comprobaciones.values()) else 1


def cmd_evaluar(args):
    cliente = storage.conectar()
    modelo = embeddings.cargar_modelo()
    resultado = pipeline.evaluar(cliente, modelo, coleccion=args.coleccion, salida=args.salida)
    m = resultado["metricas"]
    print(f"\nColección evaluada: {m['coleccion_evaluada']}  |  {m['configuracion_evaluada']}")
    print("| Configuración | nDCG@10 | Recall@10 | MRR@10 | ANN@10 | p50 (ms) | p95 (ms) |")
    print("|---|---|---|---|---|---|---|")
    for nombre, r in resultado["desarrollo"].items():
        k = r["ranking"]["media"]
        print(f"| {nombre} | {k['ndcg_at_10']:.4f} | {k['recall_at_10']:.4f} | {k['mrr_at_10']:.4f} "
              f"| {r['ann_at_10']:.3f} | {r['latency_p50_ms']:.2f} | {r['latency_p95_ms']:.2f} |")
    print("ANN@10 por hnsw_ef:", {ef: round(v, 3) for ef, v in m["verificacion_hnsw"]["ann_at_10_por_ef"].items()})
    print("Filtros:", [(f["workload_id"], f["resultados"], f["todos_cumplen"]) for f in m["filtros"]])
    print("Duplicados (desarrollo):", {k: m["duplicados_desarrollo"]["metricas"][k] for k in ("tp", "fp", "tn", "fn", "precision", "recall", "f1")})
    if m["comparacion_con_entrega_anterior"]:
        print("Frente a la entrega anterior:", m["comparacion_con_entrega_anterior"])
    print(f"Entregables en {resultado['salida']}; errores de validación: {resultado['errores'] or 'ninguno'}")
    return 1 if resultado["errores"] else 0


def cmd_limpiar(args):
    cliente = storage.conectar()
    if args.listar or not args.coleccion:
        for c in cliente.get_collections().collections:
            propia = c.name.startswith(storage.PREFIJO_PROYECTO)
            print(f"{c.name:<40} {cliente.count(c.name, exact=True).count:>6} puntos  "
                  f"{'(proyecto)' if propia else '(ajena: no se puede borrar desde aquí)'}")
        return 0
    if not args.confirmar:
        print(f"No se borra nada: falta --confirmar para eliminar '{args.coleccion}'")
        return 2
    storage.eliminar_coleccion(cliente, args.coleccion, permitir_referencia=args.permitir_referencia)
    print(f"Colección '{args.coleccion}' eliminada")
    return 0


def crear_parser():
    parser = argparse.ArgumentParser(prog="aurum", description="Aurum Market: búsqueda semántica y control de catálogo")
    sub = parser.add_subparsers(dest="comando", required=True)
    coleccion = lambda p: p.add_argument("--coleccion", help="colección (por defecto, la de config.toml)")

    p = sub.add_parser("ingesta", help="crea/configura la colección e ingesta el catálogo (idempotente)")
    coleccion(p)
    p.add_argument("--timeout", type=int, default=300, help="segundos máximos esperando la indexación")
    p.set_defaults(func=cmd_ingesta)

    for nombre, ayuda, func in (("buscar", "búsqueda semántica", cmd_buscar),
                                ("buscar-filtrada", "búsqueda semántica filtrada por marca", cmd_buscar_filtrada)):
        p = sub.add_parser(nombre, help=ayuda)
        p.add_argument("texto")
        p.add_argument("--top-k", type=int)
        p.add_argument("--hnsw-ef", type=int)
        coleccion(p)
        if nombre == "buscar-filtrada":
            p.add_argument("--marca", required=True, help="marca exacta (campo brand)")
        p.set_defaults(func=func)

    p = sub.add_parser("duplicados", help="decide si una alta es duplicada (--titulo o --csv)")
    p.add_argument("--titulo")
    p.add_argument("--marca")
    p.add_argument("--color")
    p.add_argument("--texto", help="texto de la ficha (por defecto, se construye con título, marca y color)")
    p.add_argument("--csv", help="CSV con incoming_id,title,brand,color,text")
    coleccion(p)
    p.set_defaults(func=cmd_duplicados)

    p = sub.add_parser("eventos", help="aplica los 24 eventos dos veces sobre una colección independiente")
    coleccion(p)
    p.set_defaults(func=cmd_eventos)

    p = sub.add_parser("evaluar", help="métricas de desarrollo y entregables (resultados_*.csv, metricas_desarrollo.json)")
    coleccion(p)
    p.add_argument("--salida", help="carpeta de salida (por defecto, resultados/)")
    p.set_defaults(func=cmd_evaluar)

    p = sub.add_parser("limpiar", help="lista o elimina colecciones del proyecto (borrado solo con --confirmar)")
    p.add_argument("--coleccion", help="colección a eliminar (prefijo 'aurum_')")
    p.add_argument("--listar", action="store_true", help="solo lista las colecciones")
    p.add_argument("--confirmar", action="store_true", help="confirma el borrado")
    p.add_argument("--permitir-referencia", action="store_true", help="permite borrar la colección de referencia")
    p.set_defaults(func=cmd_limpiar)
    return parser


def main(argv=None):
    config.cargar_env()
    args = crear_parser().parse_args(argv)
    try:
        return args.func(args)
    except (storage.ConexionNoDisponible, search.ColeccionNoExiste, search.ColeccionVacia,
            PermissionError, ValueError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
