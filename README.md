# Aurum Market

Búsqueda semántica y control de catálogo sobre 15.000 productos en español, con
embeddings `intfloat/multilingual-e5-small` y Qdrant. Sin RAG ni LLM en ejecución.

## Arquitectura

```mermaid
flowchart LR
    D[datos/*.csv + manifest] --> DATA[data.py<br/>validación y saneado]
    DATA --> EMB[embeddings.py<br/>e5-small, 384 dim, normalizados<br/>caché .cache/*.npz]
    EMB --> ING[ingest.py<br/>lotes de 256, upsert idempotente]
    ING --> Q[(Qdrant 1.20.3<br/>Cosine, HNSW m=16, ef_construct=100<br/>full_scan=10 KB, índice keyword en brand)]
    Q --> SRCH[search.py<br/>top-k y filtro de marca en la consulta]
    SRCH --> DUP[duplicates.py<br/>top-5 candidatos + umbral 0.912363]
    EV[eventos_catalogo.csv] --> EVT[events.py<br/>UPSERT/DELETE ordenado]
    EVT --> QE[(aurum_products_eventos)]
    EMB --> FL[FAISS IndexFlatIP<br/>oráculo exacto]
    SRCH --> PIPE[pipeline.py + evaluation.py<br/>nDCG, Recall, MRR, ANN, latencias]
    FL --> PIPE
    DUP --> PIPE
    CFG[config.toml] --> PIPE
    PIPE --> OUT[resultados/*.csv + metricas_desarrollo.json]
    CLI[cli.py: aurum] --> ING & SRCH & DUP & EVT & PIPE
```

| Módulo | Función |
|---|---|
| `data.py` | Carga y valida el catálogo (IDs UUIDv5, nulos, recuentos) |
| `embeddings.py` | Modelo, prefijos `passage:`/`query:`, caché validada |
| `storage.py` | Conexión, configuración de colección, borrado protegido |
| `ingest.py` | Ingesta por lotes idempotente y verificaciones |
| `search.py` | Búsqueda global y filtrada, errores explícitos |
| `duplicates.py` | Candidatos, reglas de decisión y métricas |
| `events.py` | Eventos de catálogo (altas, actualizaciones, bajas) |
| `evaluation.py`, `pipeline.py` | Métricas, validadores de CSV y evaluación completa |
| `config.py` | Lectura de `config.toml` y `.env` |

## Requisitos

- Linux/WSL2, Python 3.12, [uv](https://docs.astral.sh/uv/), Docker con Compose.
- GPU CUDA opcional (se usa si existe; si no, CPU).
- Unos 8 GB de disco libres: el entorno con PyTorch y las bibliotecas CUDA ocupa ≈5,6 GB (`uv sync`, incluso sin GPU), el modelo ≈0,5 GB, la imagen de Qdrant y el volumen unos cientos de MB. Hace falta conexión la primera vez (dependencias y modelo).

## Instalación

```bash
uv sync
cp .env.example .env        # opcional: solo define QDRANT_URL
docker compose up -d        # Qdrant en 127.0.0.1:6333, volumen persistente
```

## Configuración

- `config.toml`: configuración efectiva (Qdrant, `hnsw_ef=128`, `top_k=10`, umbral de duplicados). `aurum evaluar` la lee, comprueba que coincide con el servidor y nunca la modifica.
- `.env` (opcional): `QDRANT_URL` (por defecto `http://localhost:6333`). No hay credenciales.

## Uso

Recorrido completo: preparar, ingerir, evaluar, limpiar.

```bash
uv run aurum ingesta
uv run aurum evaluar
uv run aurum limpiar --listar
```

En un equipo limpio, `ingesta` va primero: si no existe la caché de embeddings (`.cache/`, no versionada), la genera con el modelo y la guarda; `evaluar` solo lee esa caché.

Comprobar la idempotencia: repetir `uv run aurum ingesta` imprime el mismo `Recuento exacto: 15000`, y `uv run aurum eventos` aplica dos veces los 24 eventos y confirma que el estado final no cambia.

Otros comandos:

```bash
uv run aurum buscar "zapatillas deportivas para correr" --top-k 5
uv run aurum buscar-filtrada "zapatillas deportivas" --marca NIKE
uv run aurum duplicados --titulo "Zapatillas running Nike Air negras" --marca NIKE
uv run aurum eventos
uv run aurum evaluar --coleccion aurum_prueba --salida /tmp/salida
uv run aurum limpiar --coleccion aurum_prueba --confirmar
```

- `eventos` aplica los 24 eventos dos veces sobre `aurum_products_eventos`; nunca sobre `aurum_products`.
- `limpiar` no borra nada por defecto: exige `--coleccion` y `--confirmar`, solo acepta nombres con prefijo `aurum_`, y `aurum_products` además requiere `--permitir-referencia`.
- Entregables de `evaluar`: `resultados/resultados_busqueda.csv`, `resultados/resultados_duplicados.csv`, `resultados/metricas_desarrollo.json`.
- Los scripts de `experiments/` documentan el camino seguido (01–12; el 12 compara la representación `text` con solo `title`) y escriben sus JSON en `resultados/`. El 07 reingesta `aurum_products`.

## Tiempos aproximados (RTX 2060, 12 CPUs, WSL2)

| Paso | Tiempo |
|---|---|
| Carga del modelo en cada comando | ≈15 s |
| `aurum ingesta` (embeddings en caché; incluye carga del modelo e indexación hasta `green`) | ≈25 s |
| `aurum eventos` (carga del modelo, base y 2 pasadas de 24 eventos) | ≈25 s |
| `aurum evaluar` | ≈30 s |
| `uv run pytest` | ≈12 s |
| Búsqueda en Qdrant, p50 / p95 | ≈2,7 / 3,3 ms |

Generar desde cero los embeddings de `text` (sin `.cache/`) tardó 72,83 s con CUDA (medición anterior, no repetida); los de solo `title` tardaron 13,6 s (experimento 12). En CPU será más lento.

## Tests

```bash
uv run pytest
```

68 pruebas, con Qdrant en memoria (no necesitan servidor ni GPU): IDs y saneado, lotes e idempotencia, filtros y errores, eventos, métricas con resultados conocidos, formato e integridad de los CSV y coherencia de `config.toml`.

## Resolución de problemas

| Síntoma | Causa y solución |
|---|---|
| `No se puede conectar con Qdrant` | Servidor parado: `docker compose up -d` y comprobar que Docker Desktop está en marcha (WSL). |
| `La colección ... no existe` | Ejecutar `uv run aurum ingesta`. |
| `config.toml no coincide con la colección` | La colección tiene otra configuración: `uv run aurum ingesta` la actualiza sin borrar datos. |
| Falla la caché de embeddings | Se regenera sola con el modelo (necesita descargarlo la primera vez). |
| `CUDA` no disponible | Se usa CPU automáticamente; solo es más lento. |
| `limpiar` rechaza un nombre | Solo se borran colecciones `aurum_*`; la de referencia necesita `--permitir-referencia`. |
| ANN@10 distinto entre ingestas | El grafo HNSW se reconstruye en cada ingesta y no es determinista (con `hnsw_ef=128` se han visto valores entre 0,988 y 1,0); no reingestar tras generar los CSV finales. |

## Datos y licencia

Derivados del Shopping Queries Dataset de Amazon Science (Apache-2.0); ver `datos/ATRIBUCION_DATOS.md`.
