#!/usr/bin/env python3
"""
reproduce_turn.py
Reproduce un turno (game/turnX) mostrando, generación a generación,
el tablero + la pieza según el mejor cromosoma de esa generación.
"""

import os, glob, time, pygame, numpy as np

# ——— parámetros de dibujo ———
W, H, CELL = 10, 20, 30
BG, EMPTY, FILL, TXT = (0,0,0), (30,30,30), (200,200,200), (255,255,255)

# ——— piezas y minitablero ———
from game_master import SHAPES

class Board:
    def __init__(self,w=W,h=H): self.w,self.h,self.g=w,h,np.zeros((h,w),int)
    def load(self,arr): self.g = arr.copy()
    def clone(self): b=Board(self.w,self.h); b.g=self.g.copy(); return b
    def can_pl(self,sh,x,y):
        for dy,row in enumerate(sh):
            for dx,v in enumerate(row):
                if v:
                    yy,xx=y+dy,x+dx
                    if xx<0 or xx>=self.w or yy>=self.h: return False
                    if yy>=0 and self.g[yy,xx]:          return False
        return True
    def place(self,sh,x,y):
        for dy,row in enumerate(sh):
            for dx,v in enumerate(row):
                if v and y+dy>=0: self.g[y+dy,x+dx]=1

# ——— simular cromosoma ———
def simulate(b0,piece,seq):
    b=b0.clone(); shapes=SHAPES[piece]; ori,sh=0,shapes[0]
    w,h=len(sh[0]),len(sh); x,y=b.w//2,-(h+2)
    for a in seq:
        if a=='rotate':
            nxt=(ori+1)%len(shapes); sh2=shapes[nxt]
            if b.can_pl(sh2,x,y): ori,sh,w,h=nxt,sh2,len(sh2[0]),len(sh2)
        elif a=='left'  and b.can_pl(sh,x-1,y): x-=1
        elif a=='right' and b.can_pl(sh,x+1,y): x+=1
        elif a=='drop':
            while b.can_pl(sh,x,y+1): y+=1
            break
        if b.can_pl(sh,x,y+1): y+=1
        else: break
    while b.can_pl(sh,x,y+1): y+=1
    b.place(sh,x,y)
    lines = sum(b.g[i].all() for i in range(H))
    agg   = sum((H-np.where(b.g[:,c])[0][0]) if b.g[:,c].any() else 0 for c in range(W))
    fit   = lines - 0.02*agg
    return b,fit,sh,x,y        # ← devolvemos shape,x,y

# ——— dibujar tablero + overlay de pieza ———
def draw(screen,grid,sh,x0,y0,gen):
    screen.fill(BG)
    # grid
    for r in range(H):
        for c in range(W):
            col = FILL if grid[r,c] else EMPTY
            pygame.draw.rect(screen,col,(c*CELL,r*CELL,CELL-1,CELL-1))
    # overlay pieza
    for dy,row in enumerate(sh):
        for dx,v in enumerate(row):
            if v:
                yy,xx=y0+dy,x0+dx
                if 0<=yy<H and 0<=xx<W:
                    pygame.draw.rect(screen,TXT,(xx*CELL,yy*CELL,CELL-1,CELL-1))
    # texto
    font=pygame.font.SysFont(None,24)
    txt=font.render(f"Gen {gen}",True,TXT)
    screen.blit(txt,(5,H*CELL+8))
    pygame.display.flip()

# ——— reproducción de turno ———
def reproduce_turn(turn_dir,speed=0.5):

    data=np.load(os.path.join(turn_dir,"state.npz"),allow_pickle=True)
    grid0 = data["grid"]
    piece = data["next_piece"].item()
    base=Board(); base.load(grid0)

    print("grid0.sum(): " , grid0.sum())
    print("piece: " , piece)
    pops=sorted(glob.glob(os.path.join(turn_dir,"population_gen*.npy")),
                key=lambda f:int(f.split("gen")[1].split(".")[0]))

    print("pops: " , pops)

    pygame.init()
    scr=pygame.display.set_mode((W*CELL,H*CELL+40))
    pygame.display.set_caption(os.path.basename(turn_dir))

    for i,pf in enumerate(pops):
        pop=np.load(pf,allow_pickle=True)
        best_b,best_f,best_sh,best_x,best_y=None,-1e9,None,0,0
        for chromo in pop:
            b,fit,sh,x,y=simulate(base,piece,chromo)
            if fit>best_f: 
                best_b,best_f,best_sh,best_x,best_y=b,fit,sh,x,y

        draw(scr,best_b.g,best_sh,best_x,best_y,i)
        t0=time.time()
        while time.time()-t0<speed:
            for ev in pygame.event.get():
                if ev.type==pygame.QUIT: pygame.quit(); return
    time.sleep(1); pygame.quit()

# ——— main fijo ———
if __name__=="__main__":
    turn_dir = "game/turn10"   # <── ajusta al turno que quieras
    speed    = 0.8
    reproduce_turn(turn_dir,speed)
