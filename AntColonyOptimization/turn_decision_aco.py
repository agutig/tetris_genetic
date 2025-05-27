#!/usr/bin/env python3
"""
turn_decision_pso.py

Implementación de un algoritmo de optimización por enjambre de partículas (PSO),
para decidir la mejor secuencia de acciones en un único turno de Tetris.
"""

import os
import random
import numpy as np

def decide_turn_action(simulate_fn,
                       logs_root: str,
                       turn_idx: int,
                       horizon: int = 12,
                       ):
