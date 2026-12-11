"""Evaluación final: envoltorio del módulo aurum_market.pipeline (equivale a `aurum evaluar`).

La configuración sale de config.toml y no se modifica; la fase ciega no calcula métricas.
"""

import sys

from aurum_market import cli

sys.exit(cli.main(["evaluar", *sys.argv[1:]]))
