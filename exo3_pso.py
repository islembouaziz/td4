#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TD4 - Exercice 3 : PSO (Particle Swarm Optimization)
maximiser f(x) = -x^2 + 4x sur [-5, +5]   (optimum : x* = 2, f* = 4)

Q1 : 3 particules x = (2, 4, -1), v = (0,0,0), c1=0.8, c2=c3=2
     -> pbest, gbest, puis 1ere iteration detaillee (r=1 puis r=0.5)
Q2 : initialisation aleatoire de n particules + PSO complet + convergence

Usage :
    python exo3_pso.py
    python exo3_pso.py --n 40 --iterations 150 --graine 7 --plot
"""
from __future__ import annotations

import argparse
import random
from dataclasses import dataclass
from typing import List, Optional, Sequence


C1 = 0.8          
C2 = 2.0          
C3 = 2.0          
XMIN, XMAX = -5.0, 5.0


def f(x: float) -> float:
    """Fonction objectif a MAXIMISER : f(x) = -x^2 + 4x."""
    return -x * x + 4.0 * x


@dataclass
class Particule:
    x: float          
    v: float          
    pbest: float      
    f_pbest: float   



class PSO:
    """PSO synchrone (gbest fige pendant le balayage des particules)."""

    def __init__(self, n: int = 30,
                 positions: Optional[Sequence[float]] = None,
                 velocites: Optional[Sequence[float]] = None,
                 w: float = C1, c2: float = C2, c3: float = C3,
                 xmin: float = XMIN, xmax: float = XMAX,
                 vmax: Optional[float] = None,
                 r_mode: str = "aleatoire",       
                 graine: Optional[int] = None):
        self.w, self.c2, self.c3 = w, c2, c3
        self.xmin, self.xmax, self.vmax = xmin, xmax, vmax
        self.r_mode = r_mode
        self.rng = random.Random(graine)

     
        if positions is None:
            positions = [self.rng.uniform(xmin, xmax) for _ in range(n)]
        if velocites is None:
            vi = vmax if vmax is not None else 0.1 * (xmax - xmin)
            velocites = [self.rng.uniform(-vi, vi) for _ in positions]
        if len(positions) != len(velocites):
            raise ValueError("positions et velocites de tailles differentes")

        self.essaim: List[Particule] = []
        for x, v in zip(positions, velocites):
            fx = f(x)
            self.essaim.append(Particule(x=x, v=v, pbest=x, f_pbest=fx))

        best = max(self.essaim, key=lambda p: p.f_pbest)   
        self.gbest, self.f_gbest = best.pbest, best.f_pbest

        self.historique: List[float] = [self.f_gbest]     
        self.traces: List[List[float]] = [[p.x for p in self.essaim]]


    def _tirer_r(self):
        if self.r_mode == "un":
            return 1.0, 1.0
        if self.r_mode == "demi":
            return 0.5, 0.5
        return self.rng.random(), self.rng.random()

    def _borner_v(self, v: float) -> float:
        if self.vmax is None:
            return v
        return max(-self.vmax, min(self.vmax, v))

    def _borner_x(self, x: float) -> float:
        return max(self.xmin, min(self.xmax, x))


    def iteration(self, verbose: bool = False):
        g = self.gbest                      # version synchrone
        for k, p in enumerate(self.essaim, start=1):
            r1, r2 = self._tirer_r()
            inertie = self.w * p.v
            cognitif = self.c2 * r1 * (p.pbest - p.x)
            social = self.c3 * r2 * (g - p.x)

            v_new = self._borner_v(inertie + cognitif + social)
            x_brut = p.x + v_new
            x_new = self._borner_x(x_brut)
            ecrete = abs(x_new - x_brut) > 1e-12
            fx = f(x_new)

            ameliore = fx > p.f_pbest       # amelioration STRICTE
            if ameliore:
                p.pbest, p.f_pbest = x_new, fx
            p.x, p.v = x_new, v_new

            if verbose:
                print(f"  P{k}: r1={r1:.2f} r2={r2:.2f} | "
                      f"inertie={inertie:+7.3f}  cognitif={cognitif:+7.3f}  "
                      f"social={social:+7.3f}  -> v={v_new:+7.3f} ; "
                      f"x={x_new:+7.3f}{' (ecrete)' if ecrete else ''} ; "
                      f"f={fx:+7.3f} ; pbest={p.pbest:+7.3f}"
                      f"{'  *ameliore*' if ameliore else ''}")

        best = max(self.essaim, key=lambda p: p.f_pbest)
        if best.f_pbest > self.f_gbest:
            self.gbest, self.f_gbest = best.pbest, best.f_pbest
        self.historique.append(self.f_gbest)
        self.traces.append([p.x for p in self.essaim])
        return self.gbest, self.f_gbest

    # --------------------------------------------------- boucle principale
    def resoudre(self, max_iter: int = 100, tol: float = 1e-12,
                 patience: int = 40, verbose_every: int = 0):
        stagnation = 0
        for t in range(1, max_iter + 1):
            avant = self.f_gbest
            self.iteration()
            stagnation = 0 if self.f_gbest - avant > tol else stagnation + 1
            if verbose_every and (t == 1 or t % verbose_every == 0):
                print(f"  it {t:4d} : gbest = {self.gbest:+.8f}   "
                      f"f(gbest) = {self.f_gbest:.10f}")
            if stagnation >= patience:
                print(f"  arret a l'iteration {t} : stagnation de f(gbest)")
                break
        return self.gbest, self.f_gbest

    def tableau(self, titre: str):
        print(f"\n  {titre}")
        print("   i |     x_i     |     v_i     |   f(x_i)   |   pbest_i   | f(pbest_i)")
        print("  ---+-------------+-------------+------------+-------------+-----------")
        for k, p in enumerate(self.essaim, 1):
            print(f"  {k:2d} | {p.x:+11.4f} | {p.v:+11.4f} | {f(p.x):+10.4f} "
                  f"| {p.pbest:+11.4f} | {p.f_pbest:+10.4f}")
        print(f"  gbest = {self.gbest:+.4f} ; f(gbest) = {self.f_gbest:+.4f}")


# ============================================================  QUESTION 1
def question1(r_mode: str = "un"):
    etiquette = {"un": "r1 = r2 = 1", "demi": "r1 = r2 = 0.5"}[r_mode]
    print("\n" + "=" * 74)
    print(f"QUESTION 1  --  3 particules, calcul detaillee avec {etiquette}")
    print("=" * 74)
    pso = PSO(positions=[2.0, 4.0, -1.0], velocites=[0.0, 0.0, 0.0],
              r_mode=r_mode, vmax=None, graine=0)
    pso.tableau("Etat initial (generation 0) : pbest_i = x_i")
    print("\n  a) pbest_i^0 = x_i^0  (aucun historique)")
    print(f"  b) gbest^0 = {pso.gbest:+.1f}  avec f = {pso.f_gbest:+.1f}")
    print("\n  c) ITERATION 1 (detail des 3 termes de la velocite) :")
    pso.iteration(verbose=True)
    pso.tableau("Etat apres l'iteration 1")


# ============================================================  QUESTION 2
def question2(n=30, max_iter=100, graine=2026, plot=False):
    print("\n" + "=" * 74)
    print(f"QUESTION 2  --  essaim aleatoire de {n} particules (vmax = 2)")
    print("=" * 74)
    pso = PSO(n=n, vmax=0.2 * (XMAX - XMIN), r_mode="aleatoire", graine=graine)
    print(f"  gbest initial = {pso.gbest:+.6f} ; f = {pso.f_gbest:.6f}")
    x, fx = pso.resoudre(max_iter=max_iter, verbose_every=10)
    print(f"\n  >> Solution trouvee : x* = {x:.10f} ; f(x*) = {fx:.10f}")
    print(f"  >> Optimum theorique : x = 2 ; f = 4")
    print(f"  >> Erreur absolue    : |x*-2| = {abs(x - 2):.2e} ; "
          f"|f*-4| = {abs(fx - 4):.2e}")
    print(f"  >> Iterations effectuees : {len(pso.historique) - 1}"
          f"  (complexite O(T*n) = O({len(pso.historique) - 1}*{n}))")
    if plot:
        tracer(pso)


def tracer(pso: PSO):
    """Graphes optionnels : convergence de f(gbest) + trajectoires."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("  (matplotlib absent : graphes non affiches)")
        return
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(pso.historique, lw=2)
    ax[0].axhline(4.0, ls="--", color="red", label="optimum f = 4")
    ax[0].set_xlabel("iteration"); ax[0].set_ylabel("f(gbest)")
    ax[0].set_title("Convergence du PSO"); ax[0].legend(); ax[0].grid(True)

    traces = list(zip(*pso.traces))
    for i, tr in enumerate(traces):
        ax[1].plot(tr, alpha=0.6, label=f"P{i+1}" if len(traces) <= 8 else None)
    ax[1].axhline(2.0, ls="--", color="red", label="x* = 2")
    ax[1].set_xlabel("iteration"); ax[1].set_ylabel("position x")
    ax[1].set_title("Trajectoires des particules"); ax[1].legend(); ax[1].grid(True)
    plt.tight_layout(); plt.show()


# ------------------------------------------------------------------- main
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="TD4 Ex.3 : PSO")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--iterations", type=int, default=100)
    ap.add_argument("--graine", type=int, default=2026)
    ap.add_argument("--plot", action="store_true")
    args = ap.parse_args()

    print("f(x) = -x^2 + 4x = -(x-2)^2 + 4  ->  max = 4 en x = 2")
    print(f"c1(inertie) = {C1} ; c2(cognitif) = {C2} ; c3(social) = {C3}")
    question1("un")
    question1("demi")
    question2(args.n, args.iterations, args.graine, args.plot)