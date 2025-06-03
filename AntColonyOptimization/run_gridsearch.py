#!/usr/bin/env python3
"""
grid_search.py

Lee un archivo de configuración (config.yaml), itera sobre todas las
combinaciones posibles de parámetros variables 
(num_ants, num_iters, alpha, rho, Q),
ejecuta run_pipeline(...) para cada combinación, mide el tiempo de cada
iteración, y finalmente guarda todos los resultados en un CSV usando pandas,
sin crear carpetas de logs.
"""

import itertools
import argparse
import yaml     # pip install pyyaml
import pandas as pd  # pip install pandas
import time  # Para medir el tiempo de ejecución

# Importamos la función run_pipeline definida en tu script ACO
from run_pipeline import run_pipeline


def load_config(path_config: str) -> dict:
    """
    Carga y devuelve la configuración (parámetros fijos y variables)
    desde un archivo YAML.
    """
    with open(path_config, 'r') as f:
        return yaml.safe_load(f)


def make_combinations(variable_params: dict):
    """
    Dada la sección 'variable' del config, devuelve un generador
    que produce dicts {
        'num_ants': ...,
        'num_iters': ...,
        'alpha': ...,
        'rho': ...,
        'Q': ...
    }
    para cada combinación posible.
    """
    keys = list(variable_params.keys())
    valores = [variable_params[k] for k in keys]
    for combinacion in itertools.product(*valores):
        yield dict(zip(keys, combinacion))


def run_grid_search(path_config: str, output_csv: str):
    # 1) Cargar configuración
    cfg = load_config(path_config)
    fixed = cfg.get('fixed', {})
    variable = cfg.get('variable', {})

    # 2) Extraer parámetros fijos
    max_turns = fixed.get('max_turns', 100)
    horizon   = fixed.get('horizon', 15)

    # 3) Preparar lista para acumular resultados
    resultados = []

    # 4) Iterar sobre todas las combinaciones de parámetros variables
    for combo in make_combinations(variable):
        num_ants  = combo.get('num_ants')
        num_iters = combo.get('num_iters')
        alpha     = combo.get('alpha')
        rho       = combo.get('rho')
        Q         = combo.get('Q')

        print(f"Ejecutando: num_ants={num_ants}, num_iters={num_iters}, "
              f"alpha={alpha}, rho={rho}, Q={Q}")

        # 4.1) Medir tiempo de inicio
        start_time = time.perf_counter()

        # 4.2) Ejecutar la pipeline sin registrar logs (logs_root vacío)
        turns_played, final_score = run_pipeline(
            logs_root="",           # No se crearán ni usarán logs
            max_turns=max_turns,
            horizon=horizon,
            num_ants=num_ants,
            num_iters=num_iters,
            alpha=alpha,
            rho=rho,
            Q=Q
        )

        # 4.3) Medir tiempo de fin y calcular elapsed
        end_time = time.perf_counter()
        elapsed = end_time - start_time

        # (Opcional) Mostrar también el tiempo por consola
        print(f"  → Tiempo de ejecución: {elapsed:.4f} segundos")

        # 4.4) Almacenar resultado en la lista, incluyendo elapsed_time
        resultados.append({
            'num_ants':     num_ants,
            'num_iters':    num_iters,
            'alpha':        alpha,
            'rho':          rho,
            'Q':            Q,
            'turns_played': turns_played,
            'final_score':  final_score,
            'elapsed_time': elapsed
        })

    # 5) Convertir la lista a DataFrame y volcar a CSV
    df = pd.DataFrame(resultados, columns=[
        'num_ants',
        'num_iters',
        'alpha',
        'rho',
        'Q',
        'turns_played',
        'final_score',
        'elapsed_time'
    ])
    df.to_csv(output_csv, index=False)
    print(f"\nGridSearch (ACO) completado. Resultados guardados en '{output_csv}'.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="GridSearch sobre parámetros de ACO para Tetris. "
                    "Lee config.yaml y almacena resultados en un CSV con pandas, "
                    "sin generar logs de ejecución. Además, registra el tiempo de cada iteración."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="AntColonyOptimization/grid_search_aco.yml",
        help="Ruta al archivo de configuración (YAML)."
    )
    parser.add_argument(
        "--output",
        type=str,
        default="AntColonyOptimization/results_aco.csv",
        help="Nombre del CSV donde guardar resultados."
    )
    args = parser.parse_args()

    run_grid_search(path_config=args.config, output_csv=args.output)
