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

def decide_turn_action(simulate_fn,
                       logs_root: str,
                       turn_idx: int,
                       horizon: int = 12,
                       num_ants: int = 100,
                       num_iters: int = 100, 
                       alpha: float = 1.0,
                       rho: float = 0.25,
                       Q: float = 1.0):
    """
    simulate_fn: función que recibe una lista de acciones (lista de strings)
                  y devuelve un float (fitness).
    logs_root:   ruta donde se guardará la carpeta 'turn{turn_idx}'.
    turn_idx:    índice del turno actual (0, 1, 2, ...).
    horizon:     longitud de la secuencia de acciones a optimizar.
    num_ants:    número de hormigas (soluciones) a generar.
    num_iters:   número de iteraciones del algoritmo ACO.
    alpha:       peso de la feromona en la decisión de las hormigas.
    rho:         tasa de evaporación de la feromona.
    Q:           constante de refuerzo para actualizar la feromona.
    Devuelve:
        best_seq: la secuencia de acciones óptima encontrada (lista de strings).
    """
    # 0) Prepara la carpeta de logs para este turno
    if logs_root != "":
        turn_dir = os.path.join(logs_root, f"turn{turn_idx}")
        os.makedirs(turn_dir, exist_ok=True)

    # 1) Inicializar feromonas
    pheromones = np.ones((horizon, len(ACTIONS)), dtype=float)
    epsilon = 1e-12 

    best_seq = None
    best_fitness = float('-inf')

    # 2) Bucle de iteraciones del ACO
    for iteration in range(num_iters):
        all_ants = []
        all_fitness = []
        all_normfit = []  

        for _ in range(num_ants):
            sequence = []
            for t in range(horizon):
                # Decidir acción basada en feromonas y heurística
                probs = pheromones[t] ** alpha
                s = probs.sum()
                if s <= 0 or not np.isfinite(s):
                    probs[:] = 1.0 / len(ACTIONS)      # distribución segura
                else:
                    probs /= s
                ant_action = np.random.choice(ACTIONS, p=probs)
                sequence.append(ant_action)

            # Evaluar la secuencia generada
            fitness = simulate_fn(sequence)

             # Ignora valores no finitos y corta refuerzo negativo
            if not np.isfinite(fitness):
                 continue
            norm_fitness = max(fitness, 0.0)


            all_ants.append(sequence)
            all_fitness.append(fitness)
            all_normfit.append(norm_fitness)

            if fitness > best_fitness:
                best_fitness = fitness
                best_seq = sequence

        # 3) Actualizar feromonas
        pheromones *= (1 - rho)
        pheromones = np.maximum(pheromones, epsilon)   # clipping

        for sequence, norm_fitness in zip(all_ants, all_normfit):
            for t, action in enumerate(sequence):
                action_idx = ACTIONS.index(action)
                pheromones[t][action_idx] += Q * norm_fitness

        pheromones = np.maximum(pheromones, epsilon)

        # 4) Guardar logs de esta iteración
        if logs_root != "":
            np.save(os.path.join(turn_dir, f"pheromones_iter{iteration}.npy"), pheromones)

    # 5) Guardar la mejor secuencia encontrada
    if logs_root != "":
        with open(os.path.join(turn_dir, "Logs.txt"), "w") as f:
            f.write(f"Final best fitness = {best_fitness:.4f}\n")

        np.save(os.path.join(turn_dir, "best_action.npy"), np.array(best_seq, dtype=object))
    return best_seq