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
from turn_decision_pso import decide_turn_action

def run_pipeline(logs_root: str, max_turns: int, num_particles: int, horizon: int,
                 inertia: float, global_acc: float, local_acc: float):
    # 1) Inicializar el “árbitro” del juego
    gm = GameMaster(logs_root=logs_root)

    try:
        # 2) Bucle de turnos
        while gm.turn < max_turns:
            # a) Definir función de simulación de fitness para este turno
            simulate_fn = gm.simulate_turn_PSO

            # b) Ejecutar GA para decidir la mejor secuencia de acciones
            best_seq = decide_turn_action(
                simulate_fn=simulate_fn,
                logs_root=logs_root,
                turn_idx=gm.turn,
                horizon=horizon,
                num_particles=num_particles,
                inertia=inertia,
                global_acc=global_acc,
                local_acc=local_acc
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
    p.add_argument("--num-particles", type=int,   default=100,
                   help="Número de partículas en el enjambre de PSO")
    p.add_argument("--inertia", type=float, default=0.5,
                   help="Inercia del algoritmo PSO")
    p.add_argument("--global-acc", type=float, default=1.5,
                   help="Factor de aceleración global del PSO")
    p.add_argument("--local-acc", type=float, default=1.5,
                   help="Factor de aceleración local del PSO")

    args = p.parse_args()
    run_pipeline(
        logs_root = args.logs_root,
        max_turns = args.max_turns,
        horizon = args.horizon,
        num_particles = args.num_particles,
        inertia= args.inertia,
        global_acc = args.global_acc,
        local_acc = args.local_acc
    )
