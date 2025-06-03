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
from turn_decision_ga import decide_turn_action

def run_pipeline(logs_root: str, max_turns: int,
                 pop_size: int, gens: int, horizon: int, mut_rate: float):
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
                pop_size=pop_size,
                gens=gens,
                horizon=horizon,
                mut_rate=mut_rate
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
    p.add_argument("--pop-size", type=int,   default=100,
                   help="Tamaño de población para el GA de cada turno")
    p.add_argument("--gens",     type=int,   default=50,
                   help="Número de generaciones del GA por turno")
    p.add_argument("--horizon",  type=int,   default=15,
                   help="Longitud de la secuencia de acciones (genes)")
    p.add_argument("--mut-rate", type=float, default=0.05,
                   help="Probabilidad de mutación por gen")

    args = p.parse_args()
    _,_ = run_pipeline(
        logs_root = args.logs_root,
        max_turns = args.max_turns,
        pop_size  = args.pop_size,
        gens      = args.gens,
        horizon   = args.horizon,
        mut_rate  = args.mut_rate
    )
