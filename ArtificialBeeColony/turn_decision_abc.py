#!/usr/bin/env python3
"""
turn_decision_pso.py

Implementación de un algoritmo de optimización por enjambre de partículas (PSO),
para decidir la mejor secuencia de acciones en un único turno de Tetris.
"""

import os
import random
import numpy as np
from scipy.special import softmax

# Acciones elementales que el agente puede tomar
ACTIONS = ['left', 'right', 'rotate', 'drop']

def _get_neighbors(sequence, mutation_rate, max_neigh_dist):
    neigh_seq = sequence.copy()
    changes = 0
    for i in range(len(neigh_seq)):
        if changes >= max_neigh_dist:
            break

        if random.random() < mutation_rate:
            idx_action = ACTIONS.index(neigh_seq[i])
            idx_action += random.choice([-1, 1])
            idx_action = np.clip(idx_action, 0, len(ACTIONS) - 1)
            neigh_seq[i] = ACTIONS[idx_action]
            changes += 1

    return neigh_seq

def decide_turn_action(simulate_fn,
                       logs_root: str,
                       turn_idx: int,
                       horizon: int = 12,
                       num_employees: int = 100, # Numero de abejas empleadas o fuentes de comida
                       num_iters: int = 100,
                       max_neigh_dist: int = 3,
                       mutation_rate: float = 0.2,
                       scout_limit: int = 5):
    
    """
    simulate_fn:    función que recibe una lista de acciones (lista de strings,
                        longitud = horizon) y devuelve un float (fitness).
    logs_root:      ruta donde se guardará la carpeta 'turn{turn_idx}'.
    turn_idx:       índice del turno actual (0, 1, 2, ...).
    horizon:        longitud de cada secuencia de acciones.
    num_employees:  número de abejas empleadas (fuentes de comida).
    num_iters:      número de iteraciones del algoritmo ABC.
    max_neigh_dist: distancia máxima de mutación para generar vecinos.
    mutation_rate:  probabilidad de mutar cada acción en una secuencia.
    scout_limit:    número de iteraciones sin mejora antes de abandonar una fuente de comida.
    """

    # 0) Prepara la carpeta de logs para este turno
    if logs_root != "":
        turn_dir = os.path.join(logs_root, f"turn{turn_idx}")
        os.makedirs(turn_dir, exist_ok=True)

    # 1) Inicializar fuentes de comida
    employees = {}
    for i in range(num_employees):
        sequence = [random.choice(ACTIONS) for _ in range(horizon)]
        fitness = simulate_fn(sequence)
        scout_limit = 0
        employees[i] = {
            'sequence': sequence, 
            'fitness': fitness, 
            'scout_limit': scout_limit
        }

    best_seq = employees[np.argmax([emp['fitness'] for emp in employees.values()])]['sequence']
    best_fitness = max(emp['fitness'] for emp in employees.values())

    # 2) Bucle de iteraciones del ABC
    for iter in range(num_iters):
        # 2.1 ) Fase de exploración (Employed Bees)
        for i in range(num_employees):
            # Seleccionar vecinos de cada fuente de comida
            neighbor = _get_neighbors(employees[i]['sequence'], mutation_rate, max_neigh_dist)
            neighbor_fitness = simulate_fn(neighbor)
            if neighbor_fitness > employees[i]['fitness']:
                employees[i]['sequence'] = neighbor
                employees[i]['fitness'] = neighbor_fitness
                employees[i]['scout_limit'] = 0
            else:
                employees[i]['scout_limit'] += 1

        # 2.2) Fase de selección (Onlooker Bees)
        onlook_probs = softmax([emp["fitness"] for emp in employees.values()])
        for _ in range(num_employees):
            selected_onlook = np.random.choice(list(employees.keys()), p=onlook_probs)
            neighbor = _get_neighbors(employees[selected_onlook]['sequence'], mutation_rate, max_neigh_dist)
            fitness = simulate_fn(neighbor)
            if fitness > employees[selected_onlook]['fitness']:
                employees[selected_onlook]['sequence'] = neighbor
                employees[selected_onlook]['fitness'] = fitness
                employees[selected_onlook]['scout_limit'] = 0
            else:  
                employees[selected_onlook]['scout_limit'] += 1

        # 2.3) Fase de abandono (Scout Bees)
        for i in range(num_employees):
            if employees[i]['scout_limit'] >= scout_limit:
                # Comenzar exploración
                new_sequence = [random.choice(ACTIONS) for _ in range(horizon)]
                new_fitness = simulate_fn(new_sequence)
                employees[i] = {
                    'sequence': new_sequence, 
                    'fitness': new_fitness, 
                    'scout_limit': 0
                }

        # 3) Seleccionar la mejor secuencia
        best_employee = np.argmax([emp['fitness'] for emp in employees.values()])
        if employees[best_employee]['fitness'] > best_fitness:
            best_fitness = employees[best_employee]['fitness']
            best_seq = employees[best_employee]['sequence']

        # 4) Guardar logs de esta iteración
        if logs_root != "":
            np.save(os.path.join(turn_dir, f"employees_iter{iter}.npy"), employees)

    if logs_root != "":
        # 5) Guardar la mejor secuencia encontrada
        with open(os.path.join(turn_dir, "Logs.txt"), "w") as f:
            f.write(f"Final best fitness = {best_fitness:.4f}\n")
        np.save(os.path.join(turn_dir, "best_action.npy"), np.array(best_seq, dtype=object))

    return best_seq