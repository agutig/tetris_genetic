#!/usr/bin/env python3
"""
turn_decision_pso.py

Implementación de un algoritmo de optimización por enjambre de partículas (PSO),
para decidir la mejor secuencia de acciones en un único turno de Tetris.
"""

import os
import random
import numpy as np

# Acciones elementales que el agente puede tomar
ACTIONS = ['left', 'right', 'rotate', 'drop']

def decode_particle(position):
    """Convierte una posición continua en una secuencia de acciones discretas."""
    return [ACTIONS[int(np.clip(round(x), 0, len(ACTIONS) - 1))] for x in position]


def decide_turn_action(simulate_fn,
                       logs_root: str,
                       turn_idx: int,
                       horizon: int = 12,
                       num_particles: int = 100,
                       num_iters: int = 200,
                       inertia: float = 0.5,
                       global_acc = 1.5,
                       local_acc = 1.5):
    """
    simulate_fn: función que recibe una lista de acciones (lista de strings)
                  y devuelve un float (fitness).

    logs_root:   ruta donde se guardará la carpeta 'turn{turn_idx}'.
    turn_idx:    índice del turno actual (0, 1, 2, ...).
    num_particles: número de partículas en el enjambre.
    """

    # 0) Inicializa la carpeta de logs para este turno

    if logs_root != "":
        turn_dir = os.path.join(logs_root, f"turn{turn_idx}")
        os.makedirs(turn_dir, exist_ok=True)

    # 1) Inicializa partículas aleatorias
    particles = {}
    for i in range(num_particles):
        pos = np.random.uniform(0, len(ACTIONS) - 1, size=horizon).tolist()
        vel = [0 for _ in range(horizon)]
        particles[i] = {
            'position': pos,
            'velocity': vel,
            'best_position': pos.copy(),
            'best_value': float('-inf')
        }

    global_best_position = particles[0]['best_position']
    global_best_value = float('-inf')

    # 2) Algorithmo PSO
    log_lines = []
    for iteration in range(num_iters):
        for idx, particle in particles.items():
            action_seq = decode_particle(particle['position'])
            fitness = simulate_fn(action_seq)

            # Actualizar mejor local
            if fitness > particle['best_value']:
                particle['best_value'] = fitness
                particle['best_position'] = particle['position'].copy()

            # Actualizar mejor global
            if fitness > global_best_value:
                global_best_value = fitness
                global_best_position = particle['position'].copy()

        # Actualizar partículas
        for particle in particles.values():
            for j in range(horizon):
                r1, r2 = random.random(), random.random()
                vel = (
                    inertia * particle['velocity'][j]
                    + global_acc * r1 * (global_best_position[j] - particle['position'][j])
                    + local_acc * r2 * (particle['best_position'][j] - particle['position'][j])
                )
                particle['velocity'][j] = vel
                particle['position'][j] += vel

        log_lines.append(f"Iter {iteration}: Best fitness = {global_best_value:.4f}")

    # 3) Extraer mejor particula encontrada
    best_seq = decode_particle(global_best_position)

    # 4) Guardar logs y resultados
    if logs_root != "":
        np.save(os.path.join(turn_dir, "best_action.npy"), np.array(best_seq, dtype=object))
        with open(os.path.join(turn_dir, "Logs.txt"), "w") as f:
            f.write("\n".join(log_lines))
            f.write(f"\nFinal best fitness = {global_best_value:.4f}\n")

    return best_seq