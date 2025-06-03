#!/usr/bin/env python3
"""
game_master.py

Define la clase GameMaster que almacena el estado del juego,
gestiona la métrica (score, turnos) y permite simular o ejecutar
un único turno con un vector de acciones.
También guarda en disco el estado y la acción elegida por turno.
"""

import os
import random
import copy
import numpy as np

# ——— Parámetros del tablero ———
BOARD_WIDTH  = 10 
BOARD_HEIGHT = 20

# ——— Tetrominos y sus rotaciones ———
SHAPES = {
    'I': [
        [[0,0,0,0],
         [1,1,1,1],
         [0,0,0,0],
         [0,0,0,0]],

        [[0,0,1,0],
         [0,0,1,0],
         [0,0,1,0],
         [0,0,1,0]],
    ],
    'O': [
        [[0,0,0,0],
         [0,1,1,0],
         [0,1,1,0],
         [0,0,0,0]],
    ],
    'T': [
        [[0,0,0,0],
         [1,1,1,0],
         [0,1,0,0],
         [0,0,0,0]],

        [[0,1,0,0],
         [1,1,0,0],
         [0,1,0,0],
         [0,0,0,0]],

        [[0,1,0,0],
         [1,1,1,0],
         [0,0,0,0],
         [0,0,0,0]],

        [[0,1,0,0],
         [0,1,1,0],
         [0,1,0,0],
         [0,0,0,0]],
    ],
    'S': [
        [[0,0,0,0],
         [0,1,1,0],
         [1,1,0,0],
         [0,0,0,0]],

        [[1,0,0,0],
         [1,1,0,0],
         [0,1,0,0],
         [0,0,0,0]],
    ],
    'Z': [
        [[0,0,0,0],
         [1,1,0,0],
         [0,1,1,0],
         [0,0,0,0]],

        [[0,1,0,0],
         [1,1,0,0],
         [1,0,0,0],
         [0,0,0,0]],
    ],
    'J': [
        [[0,0,0,0],
         [1,1,1,0],
         [0,0,1,0],
         [0,0,0,0]],

        [[0,1,0,0],
         [0,1,0,0],
         [1,1,0,0],
         [0,0,0,0]],

        [[1,0,0,0],
         [1,1,1,0],
         [0,0,0,0],
         [0,0,0,0]],

        [[0,1,1,0],
         [0,1,0,0],
         [0,1,0,0],
         [0,0,0,0]],
    ],
    'L': [
        [[0,0,0,0],
         [1,1,1,0],
         [1,0,0,0],
         [0,0,0,0]],

        [[1,1,0,0],
         [0,1,0,0],
         [0,1,0,0],
         [0,0,0,0]],

        [[0,0,1,0],
         [1,1,1,0],
         [0,0,0,0],
         [0,0,0,0]],

        [[0,1,0,0],
         [0,1,0,0],
         [0,1,1,0],
         [0,0,0,0]],
    ],
}

# ——— Acciones elementales ———
ACTIONS = ['left', 'right', 'rotate', 'drop']

class GameOver(Exception):
    """Se lanza cuando el juego ha terminado."""
    pass

class Board:
    """Gestiona la lógica del grid: colisiones, colocación y heurística."""
    def __init__(self, width=BOARD_WIDTH, height=BOARD_HEIGHT):
        self.width  = width
        self.height = height
        self.grid   = np.zeros((height, width), dtype=int)

    def clone(self):
        """Devuelve una copia profunda del tablero."""
        b2 = Board(self.width, self.height)
        b2.grid = self.grid.copy()
        return b2

    def can_place(self, shape, x, y):
        """Comprueba si cabe la pieza 'shape' en (x,y)."""
        for dy, row in enumerate(shape):
            for dx, v in enumerate(row):
                if v:
                    yy, xx = y+dy, x+dx
                    if xx < 0 or xx >= self.width or yy >= self.height:
                        return False
                    if yy >= 0 and self.grid[yy,xx]:
                        return False
        return True

    def place(self, shape, x, y):
        """
        Fija la pieza y borra líneas completas.
        Devuelve el número de líneas eliminadas.
        """
        overflow = False
        for dy, row in enumerate(shape):
            for dx, v in enumerate(row):
                if v:
                    yy = y + dy
                    if yy < 0:
                        overflow = True        # parte de la pieza fuera
                    else:
                        self.grid[yy, x+dx] = 1


        full = [i for i in range(self.height) if self.grid[i].all()]
        if full:
            self.grid = np.delete(self.grid, full, axis=0)
            self.grid = np.vstack([
                np.zeros((len(full), self.width), dtype=int),
                self.grid
            ])
        return len(full), self.grid , overflow

    def aggregate_height(self):
        """Suma de alturas de todas las columnas."""
        total = 0
        for x in range(self.width):
            ys = np.where(self.grid[:,x])[0]
            if len(ys):
                total += (self.height - ys[0])
        return total
    
    def holes(self):
        """Cuenta los huecos (celdas vacías sobre celdas ocupadas)."""
        holes = 0
        for x in range(self.width):
            found_block = False
            for y in range(self.height):
                if self.grid[y, x] == 1:
                    found_block = True
                elif found_block and self.grid[y, x] == 0:
                    holes += 1
        return holes
    
    def bumpiness(self):
        """Calcula la 'bumpiness' (diferencia de altura entre columnas adyacentes)."""
        total = 0
        for x in range(self.width - 1):
            h1 = np.where(self.grid[:,x])[0]
            h2 = np.where(self.grid[:,x+1])[0]
            if len(h1) and len(h2):
                total += abs((self.height - h1[0]) - (self.height - h2[0]))
        return total
    
    def complete_lines(self):
        """Cuenta el número de líneas completas en el grid."""
        return np.sum(self.grid.all(axis=1))
    
    def load(self, array_20x10: np.ndarray) -> None:
        """Sobrescribe el grid actual con el array pasado."""
        if array_20x10.shape != (self.height, self.width):
            raise ValueError("Dimensiones de grid incorrectas")
        self.grid = array_20x10.copy()

class GameMaster:
    """
    Almacena el estado global de la partida, permite simular o ejecutar
    un único turno con un vector de acciones, y guarda logs por turno.
    """
    def __init__(self, logs_root="game", max_turns= 10000):
        self.board      = Board()
        self.score      = 0
        self.turn       = 0
        self.logs_root  = logs_root
        self.max_turns  = max_turns
        self.game_over  = False
        if self.logs_root != "":
            os.makedirs(self.logs_root, exist_ok=True)
        self.next_piece = self._sample_piece()

    def _sample_piece(self):
        """Muestrea aleatoriamente la próxima tetromino."""
        return random.choice(list(SHAPES.keys()))

    def get_current_state(self):
        """
        Devuelve una copia del estado actual:
        - grid: numpy array (height×width)
        - next_piece: letra de la tetromino
        """
        return self.board.grid.copy(), self.next_piece

    def simulate_turn(self, action_seq):
        """
        Simula en un tablero clonado la secuencia de acciones
        para la pieza actual, sin modificar el estado real.
        Devuelve la fitness (líneas - 0.02 * altura agregada).
        """
        b2 = self.board.clone()
        lines_cleared, _, _ = self._apply_sequence(b2, self.next_piece, action_seq)
        agg_height = b2.aggregate_height()
        holes = b2.holes()
        bumpiness = b2.bumpiness()
        
        return (
            (+0.76) * (lines_cleared ** 2) +
            (-0.51) * agg_height +
            (-0.36) * holes +
            (-0.18) * bumpiness 
        )

    def _commit_and_save_turn(self, board, lines, agg_h, piece, action_seq):
        """
        Actualiza el tablero y la puntuación, y guarda en disco
        los datos del turno actual:
          - state.npz (grid + next_piece)
          - best_action.npy
          - Logs.txt
        """

        # 2) Preparar carpeta del turno
        turn_dir = os.path.join(self.logs_root, f"turn{self.turn}")
        os.makedirs(turn_dir, exist_ok=True)

        # 3) Guardar estado y pieza
        np.savez(
            os.path.join(turn_dir, "state.npz"),
            grid=self.board.grid.copy(),
            next_piece=piece
        )

        # 4) Guardar acción óptima
        np.save(
            os.path.join(turn_dir, "best_action.npy"),
            np.array(action_seq, dtype=object)
        )

        # 5) Guardar métricas en Logs.txt
        with open(os.path.join(turn_dir, "Logs.txt"), "w") as f:
            f.write(f"lines_cleared: {lines}\n")
            f.write(f"aggregate_height: {agg_h}\n")
            f.write(f"fitness: {lines - 0.02*agg_h:.4f}\n")
            f.write(f"total_score: {self.score}\n")

        grid_txt = os.path.join(turn_dir, "final_grid.txt")
        with open(grid_txt, "w") as f:
            for row in self.board.grid:
                # convierte [0,1,1,0,...] en "0110..."
                line = "".join(str(int(cell)) for cell in row)
                f.write(line + "\n")

    def _check_game_over(self):
        """Comprueba si se ha alcanzado game over (turnos o altura)."""
        # Límite de turnos
        if self.max_turns is not None and self.turn >= self.max_turns:
            self.game_over = True
            raise GameOver(f"Se alcanzó el límite de {self.max_turns} turnos.")

        # Colisión al aparecer la pieza
        shapes = SHAPES[self.next_piece]
        shape = shapes[0]
        h = len(shape)
        x = self.board.width // 2
        y = -h
        if not self.board.can_place(shape, x, y):
            self.game_over = True
            raise GameOver("No hay espacio para la nueva pieza: ¡Game Over!")

    def play_turn(self, action_seq):
        """
        Ejecuta realmente el turno:
         - Simula y fija la pieza en el tablero real
         - Actualiza score y turn
         - Guarda en disco state.npy, best_action.npy y Logs.txt
         - Muestrea la next_piece
        Devuelve el siguiente estado (grid, next_piece).
        """

        if self.game_over:
            raise GameOver("")
        
        self._check_game_over()

        # Estado antes de jugar
        piece = self.next_piece
        # Clonamos y aplicamos secuencia sobre el clon
        b2 = self.board.clone()
        lines, agg_h, board = self._apply_sequence(b2, piece, action_seq)

        if self.logs_root != "":
            self._commit_and_save_turn(b2, lines, agg_h, piece, action_seq)
        self.turn += 1

        # Actualizamos el tablero real y la puntuación
        self.board = board
        self.score += lines

        self.next_piece = self._sample_piece()
        return self.get_current_state()

    def _apply_sequence(self, board, piece, seq):

        shapes = SHAPES[piece]
        ori, shape = 0, shapes[0]
        w, h = len(shape[0]), len(shape)
        x = board.width //2
        y = -h #-(h + 2) 

        for a in seq:
            if a == 'rotate':
                nxt, sh = (ori + 1) % len(shapes), shapes[(ori + 1) % len(shapes)]
                if board.can_place(sh, x, y):
                    ori, shape, w, h = nxt, sh, len(sh[0]), len(sh)
            elif a == 'left'  and board.can_place(shape, x-1, y): x -= 1
            elif a == 'right' and board.can_place(shape, x+1, y): x += 1
            elif a == 'drop':
                while board.can_place(shape, x, y+1):
                    y += 1
                break

            if board.can_place(shape, x, y+1): y += 1
            else: break

        # HARD-DROP FINAL para garantizar que la pieza se incruste
        while board.can_place(shape, x, y+1):
            y += 1

        lines, grid, overflow = board.place(shape, x, y)
        if overflow:
            raise GameOver("La pieza se ha quedado por encima del tablero: ¡Game Over!")

        agg_h = board.aggregate_height()
        
        return lines, agg_h , board        # ← ahora solo dos valores

