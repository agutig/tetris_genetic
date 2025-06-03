#!/usr/bin/env python3
"""
grid_search.py

Lee un archivo de configuración (config.yaml), itera sobre todas las
combinaciones posibles de parámetros variables (pop_size, gens, mut_rate),
ejecuta run_pipeline(...) para cada combinación, y finalmente guarda
todos los resultados en un CSV usando pandas, sin crear carpetas de logs.
"""

import itertools
import argparse
import yaml  # pip install pyyaml
import pandas as pd  # pip install pandas

# Importamos tu función run_pipeline tal como está en run_pipeline.py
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
    que produce dicts {'pop_size': ..., 'gens': ..., 'mut_rate': ...}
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
    horizon = fixed.get('horizon', 15)

    # 3) Preparar lista para acumular resultados
    resultados = []

    # 4) Iterar sobre todas las combinaciones de parámetros variables
    for combo in make_combinations(variable):
        pop_size = combo.get('pop_size')
        gens     = combo.get('gens')
        mut_rate = combo.get('mut_rate')

        print(f"Ejecutando: pop_size={pop_size}, gens={gens}, mut_rate={mut_rate}")

        # 4.1) Ejecutar la pipeline sin registrar logs (logs_root vacio)
        turns_played, final_score = run_pipeline(
            logs_root="",       # No se crearán ni usarán logs
            max_turns=max_turns,
            pop_size=pop_size,
            gens=gens,
            horizon=horizon,
            mut_rate=mut_rate
        )

        # 4.2) Almacenar resultado en la lista
        resultados.append({
            'pop_size': pop_size,
            'gens':     gens,
            'mut_rate': mut_rate,
            'turns_played': turns_played,
            'final_score':  final_score
        })

    # 5) Convertir la lista a DataFrame y volcar a CSV
    df = pd.DataFrame(resultados, columns=[
        'pop_size', 'gens', 'mut_rate', 'turns_played', 'final_score'
    ])
    df.to_csv(output_csv, index=False)
    print(f"\nGridSearch completado. Resultados guardados en '{output_csv}'.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="GridSearch sobre parámetros de GA para Tetris. "
                    "Lee config.yaml y almacena resultados en un CSV con pandas, "
                    "sin generar logs de ejecución."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="GeneticAlgorithm/grid_search_ga.yaml",
        help="Ruta al archivo de configuración (YAML)."
    )
    parser.add_argument(
        "--output",
        type=str,
        default="GeneticAlgorithm/results.csv",
        help="Nombre del CSV donde guardar resultados."
    )
    args = parser.parse_args()

    run_grid_search(path_config=args.config, output_csv=args.output)
