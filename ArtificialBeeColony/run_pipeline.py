#!/usr/bin/env python3
"""
run_pipeline.py

Orquesta la ejecución completa de la partida turn-by-turn:
  1. Inicializa GameMaster, que gestiona el estado y los logs
  2. Para cada turno:
       a) Obtiene el estado actual
       b) Llama a decide_turn_action() para hallar la mejor secuencia
       c) Ejecuta play_turn() con esa secuencia, guardando estado y acción
  3. Para un número configurable de turnos o hasta que se alcance GAME OVER
"""

import argparse
from game_master import GameMaster, GameOver
from turn_decision_abc import decide_turn_action

def run_pipeline(logs_root: str, max_turns: int, horizon: int,
                 num_employees: int, num_iters: int, max_neigh_dist: int, mutation_rate: float, scout_limit: int):
    
    # 1) Inicializar el “árbitro” del juego
    gm = GameMaster(logs_root=logs_root)

    try:
    # 2) Bucle de turnos
        while gm.turn < max_turns:
            # a) Definir función de simulación de fitness para este turno
            simulate_fn = gm.simulate_turn

            # b) Ejecutar GA para decidir la mejor secuencia de acciones
            best_seq = decide_turn_action(
                simulate_fn=simulate_fn,
                logs_root=logs_root,
                turn_idx=gm.turn,
                horizon=horizon,
                num_employees=num_employees,
                num_iters=num_iters,
                max_neigh_dist=max_neigh_dist,
                mutation_rate=mutation_rate,
                scout_limit=scout_limit
            )

            # c) Jugar ese turno, actualizar estado, score y logs
            gm.play_turn(best_seq)

    except GameOver:
        print("Game Over alcanzado. Terminando la partida.")

    print(f"Pipeline completado: jugados {gm.turn} turnos, puntuación final = {gm.score}")

    return gm.turn, gm.score


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="Ejecuta la pipeline completa de Tetris por turnos usando GA"
    )
    p.add_argument("--logs-root", type=str, default="game",
                   help="Directorio raíz donde se guardarán logs por turno")
    p.add_argument("--max-turns", type=int, default=10000,
                   help="Número máximo de turnos a jugar")
    p.add_argument("--horizon", type=int, default=15,
                   help="Horizonte de búsqueda para el algoritmo PSO")
    p.add_argument("--num-employees", type=int, default=1000,
                   help="Número de abejas empleadas (fuentes de comida)")
    p.add_argument("--num-iters", type=int, default=1000,
                   help="Número de iteraciones del algoritmo ABC")
    p.add_argument("--max-neigh-dist", type=int, default=4,
                   help="Distancia máxima de mutación para vecinos")
    p.add_argument("--mutation-rate", type=float, default=0.2,
                   help="Tasa de mutación para generar vecinos")
    p.add_argument("--scout-limit", type=int, default=5,
                   help="Límite de exploración para abejas exploradoras")

    args = p.parse_args()
    run_pipeline(
        logs_root = args.logs_root,
        max_turns = args.max_turns,
        horizon = args.horizon,
        num_employees = args.num_employees,
        num_iters = args.num_iters,
        max_neigh_dist = args.max_neigh_dist,
        mutation_rate = args.mutation_rate,
        scout_limit = args.scout_limit 
    )
