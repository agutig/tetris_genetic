#!/usr/bin/env python3
"""
turn_decision_ga.py

Implementa un algoritmo genético para decidir la mejor secuencia de acciones
en un único turno de Tetris. Usa una función `simulate_fn` que, dada una lista
de acciones, devuelve un valor de fitness, y guarda en disco el historial de
poblaciones y métricas de cada generación.
"""

import os
import random
import numpy as np

# Acciones elementales que el agente puede tomar
ACTIONS = ['left', 'right', 'rotate', 'drop']

def decide_turn_action(simulate_fn,
                       logs_root: str,
                       turn_idx: int,
                       pop_size: int = 30,
                       gens: int     = 10,
                       horizon: int  = 12,
                       mut_rate: float = 0.2):
    """
    simulate_fn: función que recibe una lista de acciones (lista de strings,
                 longitud = horizon) y devuelve un float (fitness).
    logs_root:   ruta donde se guardará la carpeta 'turn{turn_idx}'.
    turn_idx:    índice del turno actual (0, 1, 2, ...).
    pop_size:    número de cromosomas en la población.
    gens:        número de generaciones a evolucionar.
    horizon:     longitud de cada cromosoma (secuencia de acciones).
    mut_rate:    probabilidad de mutar cada gen en un cromosoma.

    Devuelve:
        best_seq: la secuencia de acciones óptima encontrada (lista de strings).
    """

    # Prepara la carpeta de logs para este turno

    if logs_root != "":
        turn_dir = os.path.join(logs_root, f"turn{turn_idx}")
        os.makedirs(turn_dir, exist_ok=True)

    # 1) Inicializa población aleatoria
    population = [
        [random.choice(ACTIONS) for _ in range(horizon)]
        for _ in range(pop_size)
    ]

    log_lines = []

    # 2) Bucle de evolución
    for g in range(gens):
        # a) Evaluar fitness de cada cromosoma
        fitness_vals = [ simulate_fn(chromo) for chromo in population ]

        # b) Estadísticas y logs
        best_idx  = int(np.argmax(fitness_vals))
        best_fit  = fitness_vals[best_idx]
        avg_fit   = float(np.mean(fitness_vals))
        worst_fit = float(np.min(fitness_vals))
        log_lines.append(
            f"Generation {g}: best={best_fit:.4f}, "
            f"avg={avg_fit:.4f}, worst={worst_fit:.4f}"
        )

        # c) Guardar población actual
        pop_arr = np.array(population, dtype=object)

        if logs_root != "":
            np.save(os.path.join(turn_dir, f"population_gen{g}.npy"), pop_arr)

        # d) Selección (torneo de tamaño 3)
        parents = []
        for _ in range(pop_size):
            aspirants = random.sample(list(zip(population, fitness_vals)), 3)
            parents.append(max(aspirants, key=lambda x: x[1])[0])

        # e) Elitismo: conserva el mejor
        new_pop = [ population[best_idx] ]

        # f) Cruce y mutación hasta llenar la población
        while len(new_pop) < pop_size:
            p1, p2 = random.sample(parents, 2)
            pt = random.randint(1, horizon - 1)
            child = p1[:pt] + p2[pt:]
            # mutar cada gen con probabilidad mut_rate
            for i in range(horizon):
                if random.random() < mut_rate:
                    child[i] = random.choice(ACTIONS)
            new_pop.append(child)

        population = new_pop


    # 3) Evaluación final para elegir la mejor secuencia
    fitness_vals = [ simulate_fn(chromo) for chromo in population ]
    best_idx   = int(np.argmax(fitness_vals))
    best_seq   = population[best_idx]
    best_fit   = fitness_vals[best_idx]
    log_lines.append(f"Final best fitness = {best_fit:.4f}")

    # 4) Guardar Logs.txt y best_action.npy

    if logs_root != "":
        with open(os.path.join(turn_dir, "Logs.txt"), "w") as f:
            f.write("\n".join(log_lines))

        np.save(os.path.join(turn_dir, "best_action.npy"),
                np.array(best_seq, dtype=object))

    return best_seq
