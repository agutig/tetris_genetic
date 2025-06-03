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
from game_master import GameMaster,GameOver
from turn_decision_aco import decide_turn_action

def run_pipeline(logs_root: str, max_turns: int, horizon: int,
                  num_ants: int, num_iters: int, alpha: float, rho: float, Q: float):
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
                num_ants=num_ants,
                num_iters=num_iters,
                alpha=alpha,
                rho=rho,
                Q=Q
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
    p.add_argument("--max-turns", type=int, default=100,
                   help="Número máximo de turnos a jugar")
    p.add_argument("--horizon", type=int, default=15,
                   help="Horizonte de búsqueda para el algoritmo PSO")
    p.add_argument("--num-ants", type=int, default=100,
                   help="Número de hormigas en el algoritmo ACO")
    p.add_argument("--num-iters", type=int, default=100,
                   help="Número de iteraciones del algoritmo ACO")
    p.add_argument("--alpha", type=float, default=1.0,
                   help="Peso de la feromona en la decisión de las hormigas")
    p.add_argument("--rho", type=float, default=0.25,
                   help="Tasa de evaporación de la feromona")
    p.add_argument("--Q", type=float, default=1.0,
                   help="Constante de refuerzo para actualizar la feromona")

    args = p.parse_args()
    run_pipeline(
        logs_root = args.logs_root,
        max_turns = args.max_turns,
        horizon = args.horizon,
        num_ants = args.num_ants,
        num_iters = args.num_iters,
        alpha = args.alpha,
        rho = args.rho,
        Q = args.Q
    )
