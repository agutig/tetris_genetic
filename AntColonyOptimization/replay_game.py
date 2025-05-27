#!/usr/bin/env python3
"""
replay_demo.py
Reproduce toda la partida leyendo únicamente los ficheros
generados por run_pipeline.py:

game/
 ├─ turn0/
 │   ├─ best_action.npy    ← secuencia óptima escogida
 │   └─ state.npz          ← contiene next_piece (la pieza de ese turno)
 ├─ turn1/
 │   └─ ...
 ...

El script:
 1. Empieza con un tablero vacío.
 2. Para cada carpeta turnN, en orden:
      • Lee la pieza (`next_piece`) y la secuencia (`best_action.npy`).
      • Anima la secuencia sobre el tablero actual.
      • Fija la pieza y actualiza la puntuación.
 3. Muestra la puntuación total al final o cuando se acaben los turnos.
____________________________________________________________________
Requisitos:
    pip install pygame numpy
Ejecución:
    python replay_demo.py                # usa carpeta 'game'
    python replay_demo.py --logs game_X  # otra carpeta
    python replay_demo.py --speed 0.05   # animación más rápida
"""

import os, re, time, argparse, numpy as np, pygame, random, copy
from glob import glob

# --------------- Constantes de dibujo ----------------
BW, BH, CELL = 10, 20, 30
COL_BG    = (  0,  0,  0)
COL_EMPTY = ( 30, 30, 30)
COL_FILL  = (200,200,200)
COL_TEXT  = (255,255,255)

# --------------- Piezas (mismas que en game_master) ----------------
from game_master import SHAPES, Board, ACTIONS   # re-usa la clase Board

# ---------- utilidades ----------
def draw(screen, grid, score, turn):
    screen.fill(COL_BG)
    for r in range(BH):
        for c in range(BW):
            col = COL_FILL if grid[r,c] else COL_EMPTY
            pygame.draw.rect(screen, col, (c*CELL, r*CELL, CELL-1, CELL-1))
    font = pygame.font.SysFont(None, 24)
    txt  = font.render(f"Turn: {turn}   Score: {score}", True, COL_TEXT)
    screen.blit(txt, (5, BH*CELL - 28))
    pygame.display.flip()

def animate_seq(screen, board, piece, seq, speed):
    shapes = SHAPES[piece]
    ori, shape = 0, shapes[0]
    w, h = len(shape[0]), len(shape)
    x, y = board.width//2, -(h+2)

    for a in seq:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT: pygame.quit(); exit()

        if a=='rotate':
            new_ori = (ori+1)%len(shapes)
            sh = shapes[new_ori]
            if board.can_place(sh, x, y):
                ori, shape, w, h = new_ori, sh, len(sh[0]), len(sh)
        elif a=='left'  and board.can_place(shape, x-1, y): x-=1
        elif a=='right' and board.can_place(shape, x+1, y): x+=1
        elif a=='drop':
            while board.can_place(shape, x, y+1): y+=1
            draw_step(screen, board, shape, x, y); time.sleep(speed)
            break

        if board.can_place(shape, x, y+1): y+=1
        draw_step(screen, board, shape, x, y); time.sleep(speed)

    while board.can_place(shape, x, y+1): y+=1   # hard-drop final
    lines, _  , of= board.place(shape, x, y)
    draw(screen, board.grid, 0, 0)
    time.sleep(speed)
    return lines

def draw_step(screen, board, shape, x, y):
    temp = board.grid.copy()
    for dy,row in enumerate(shape):
        for dx,v in enumerate(row):
            if v and y+dy>=0: temp[y+dy,x+dx] = 1
    draw(screen, temp, 0, 0)

# ---------- Reproductor ----------
def replay(logs_root, speed):
    # Pygame init
    pygame.init()
    screen = pygame.display.set_mode((BW*CELL, BH*CELL))
    pygame.display.set_caption("Replay demo – leyendo logs")
    font = pygame.font.SysFont(None, 24)

    # Carga y ordena carpetas turnN
    turn_dirs = sorted(
        glob(os.path.join(logs_root, "turn*")),
        key=lambda p: int(re.search(r"turn(\d+)", p).group(1))
    )

    board = Board()
    total_score = 0
    turn_idx = 0

    for tdir in turn_dirs:
        data  = np.load(os.path.join(tdir, "state.npz"), allow_pickle=True)
        grid  = data["grid"]            # ← tablero tal cual se guardó
        piece = data["next_piece"].item()
        seq   = np.load(os.path.join(tdir, "best_action.npy"), allow_pickle=True)

        board.load(grid)                # ← **añade esta línea**
        draw(screen, board.grid, total_score, turn_idx)

        lines = animate_seq(screen, board, piece, seq, speed)
        total_score += lines
        turn_idx += 1
        draw(screen, board.grid, total_score, turn_idx-1)
        time.sleep(speed)

    # Fin
    draw(screen, board.grid, total_score, turn_idx)
    font_big = pygame.font.SysFont(None, 48)
    fin = font_big.render("Replay finished", True, COL_TEXT)
    screen.blit(fin, (20, BH*CELL//2 - 24)); pygame.display.flip()
    time.sleep(3)
    pygame.quit()
    print("Replay completo — score final:", total_score)

# ---------- main ----------
if __name__ == "__main__":

    replay("game",0.05)
