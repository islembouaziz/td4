#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TD4 - Exercice 4 : COLONIE DE FOURMIS (ACO) pour le SAC-A-DOS 0/1

Q1 : representation binaire, 2^n solutions candidates
Q2 : max sum(Vi*xi) s.c. sum(pi*xi) <= C, xi in {0,1}
Q3 : m = n fourmis constructrices (stigmergie)
Q4 : distance entre objets  d(i->j) = pj/Vj   (=> eta = Vj/pj)  + variante euclidienne
Q5 : algorithme ACO complet (2 modeles : "objet" et "binaire")
     + validation par programmation dynamique (optimum exact) et enumeration 2^n

Usage :
    python exo4_aco_knapsack.py
    python exo4_aco_knapsack.py --modele binaire --iterations 150 --runs 30
"""
from __future__ import annotations

import argparse
import itertools
import math
import random
from dataclasses import dataclass
from typing import List, Sequence, Tuple

EPS = 1e-9


# ======================================================  modele du probleme
@dataclass(frozen=True)
class Objet:
    nom: str
    valeur: float
    poids: float

    @property
    def densite(self) -> float:
        """eta_i = Vi/pi : densite de valeur (heuristique gloutonne)."""
        return self.valeur / self.poids


@dataclass
class SacADos:
    objets: List[Objet]
    capacite: float

    @property
    def n(self) -> int:
        return len(self.objets)

    def poids_total(self, x: Sequence[int]) -> float:
        return sum(o.poids for o, b in zip(self.objets, x) if b)

    def valeur_totale(self, x: Sequence[int]) -> float:
        return sum(o.valeur for o, b in zip(self.objets, x) if b)

    def realisable(self, x: Sequence[int]) -> bool:
        return self.poids_total(x) <= self.capacite + EPS

    def depuis_indices(self, indices) -> List[int]:
        x = [0] * self.n
        for i in indices:
            x[i] = 1
        return x


# --------------------------------------------------- Q1 : espace de recherche
def nb_solutions_candidates(n: int) -> int:
    """2^n vecteurs binaires (realisables ou non)."""
    return 2 ** n


def nb_solutions_realisables(pb: SacADos) -> int:
    """Comptage par DP des sous-ensembles de poids <= C (poids entiers)."""
    C = int(pb.capacite)
    cnt = [0] * (C + 1)
    cnt[0] = 1
    for o in pb.objets:
        p = int(o.poids)
        for c in range(C, p - 1, -1):          # parcours descendant : 0/1
            cnt[c] += cnt[c - p]
    return sum(cnt)


# ------------------------------------------------------ Q4 : distance/eta
def distance_objets(pb: SacADos, i: int, j: int, mode: str = "cout") -> float:
    """d(i->j) = pj/Vj  (cout d'emport)  ou  distance de profil normalisee."""
    if mode == "cout":
        return pb.objets[j].poids / pb.objets[j].valeur
    if mode == "euclidienne":
        vmax = max(o.valeur for o in pb.objets)
        dp = (pb.objets[i].poids - pb.objets[j].poids) / pb.capacite
        dv = (pb.objets[i].valeur - pb.objets[j].valeur) / vmax
        return math.hypot(dp, dv)
    raise ValueError("mode inconnu : " + mode)


# ====================================================  Q3/Q5 : la colonie
class ACO_SacADos:
    def __init__(self, pb: SacADos, alpha: float = 1.0, beta: float = 2.0,
                 rho: float = 0.15, m: int | None = None, Q: float = 1.0,
                 elite: float = 2.0, tau0: float = 1.0,
                 tau_min: float = 0.01, tau_max: float = 10.0,
                 modele: str = "objet", graine: int | None = None):
        self.pb, self.n = pb, pb.n
        self.alpha, self.beta, self.rho = alpha, beta, rho
        self.m = m if m is not None else pb.n        # Q3 : m = n fourmis
        self.Q, self.elite = Q, elite
        self.tau_min, self.tau_max = tau_min, tau_max
        self.modele = modele
        self.rng = random.Random(graine)

        d = [o.densite for o in pb.objets]
        d_bar = sum(d) / len(d)
        if modele == "objet":
            # pheromone sur les OBJETS (probleme de sous-ensemble : ordre inutile)
            self.tau = [tau0] * self.n
            self.eta = d[:]                          # eta_i = Vi/pi = 1/d(0->i)
        elif modele == "binaire":
            # pheromone sur les DECISIONS : tau[i][0]=laisser, tau[i][1]=prendre
            self.tau = [[tau0, tau0] for _ in range(self.n)]
            self.eta = [[d_bar / di, di / d_bar] for di in d]
        else:
            raise ValueError("modele inconnu : " + modele)

        self.meilleure: List[int] = [0] * self.n
        self.meilleure_valeur: float = 0.0
        self.historique: List[float] = []

    # ---------------------------------------------------- tirage roulette
    def _roulette(self, items, poids):
        total = sum(poids)
        if total <= 0:
            return self.rng.choice(items)
        t, cumul = self.rng.random() * total, 0.0
        for it, p in zip(items, poids):
            cumul += p
            if cumul >= t:
                return it
        return items[-1]

    # ------------------------------- construction : modele "objet" (Q3)
    def _construire_objet(self) -> List[int]:
        restant = self.pb.capacite
        candidats = set(range(self.n))
        choisis: List[int] = []
        while True:
            admis = [i for i in sorted(candidats)
                     if self.pb.objets[i].poids <= restant + EPS]
            if not admis:
                break
            poids = [self.tau[i] ** self.alpha * self.eta[i] ** self.beta
                     for i in admis]
            j = self._roulette(admis, poids)
            choisis.append(j)
            restant -= self.pb.objets[j].poids
            candidats.discard(j)
        return self.pb.depuis_indices(choisis)

    # ----------------------------- construction : modele "binaire" (Q1)
    def _construire_binaire(self) -> List[int]:
        x = [0] * self.n
        restant = self.pb.capacite
        ordre = list(range(self.n))
        self.rng.shuffle(ordre)                # ordre de traitement aleatoire
        for i in ordre:
            o = self.pb.objets[i]
            if o.poids > restant + EPS:
                continue                       # bit 0 force (contrainte)
            w0 = self.tau[i][0] ** self.alpha * self.eta[i][0] ** self.beta
            w1 = self.tau[i][1] ** self.alpha * self.eta[i][1] ** self.beta
            if self._roulette([0, 1], [w0, w1]) == 1:
                x[i] = 1
                restant -= o.poids
        return x

    # --------------------------------- evaporation + depot + elitisme (Q5)
    def _maj_pheromone(self, solutions, valeurs):
        ref = max(self.meilleure_valeur, EPS)
        if self.modele == "objet":
            self.tau = [t * (1.0 - self.rho) for t in self.tau]     # evaporation
            for x, val in zip(solutions, valeurs):                  # depot
                gain = self.Q * val / ref
                for i, b in enumerate(x):
                    if b:
                        self.tau[i] += gain
            for i, b in enumerate(self.meilleure):                  # elitisme
                if b:
                    self.tau[i] += self.Q * self.elite
            self.tau = [min(self.tau_max, max(self.tau_min, t)) for t in self.tau]
        else:
            self.tau = [[t * (1.0 - self.rho) for t in lg] for lg in self.tau]
            for x, val in zip(solutions, valeurs):
                gain = self.Q * val / ref
                for i, b in enumerate(x):
                    self.tau[i][b] += gain
            for i, b in enumerate(self.meilleure):
                self.tau[i][b] += self.Q * self.elite
            self.tau = [[min(self.tau_max, max(self.tau_min, t)) for t in lg]
                        for lg in self.tau]

    # ------------------------------------------------- boucle principale
    def resoudre(self, max_iter: int = 200, patience: int | None = None,
                 verbose_every: int = 20):
        construire = (self._construire_objet if self.modele == "objet"
                      else self._construire_binaire)
        stagnation = 0
        for t in range(1, max_iter + 1):
            solutions, valeurs, ameliore = [], [], False
            for _ in range(self.m):                      # m fourmis / cycle
                x = construire()
                val = self.pb.valeur_totale(x)
                solutions.append(x)
                valeurs.append(val)
                if val > self.meilleure_valeur + EPS:
                    self.meilleure_valeur, self.meilleure = val, x[:]
                    ameliore = True
            self._maj_pheromone(solutions, valeurs)
            self.historique.append(self.meilleure_valeur)
            stagnation = 0 if ameliore else stagnation + 1
            if verbose_every and (t == 1 or ameliore or t % verbose_every == 0):
                print(f"  cycle {t:3d} : V* = {self.meilleure_valeur:8.2f} "
                      f"| poids = {self.pb.poids_total(self.meilleure):5.1f}"
                      f"/{self.pb.capacite:g}")
            if patience and stagnation >= patience:
                print(f"  arret au cycle {t} (stagnation)")
                break
        return self.meilleure, self.meilleure_valeur


# ============================================  references exactes (validation)
def solution_exacte_dp(pb: SacADos) -> Tuple[List[int], float]:
    """Programmation dynamique O(n*C) : poids et capacite entiers."""
    n, C = pb.n, int(pb.capacite)
    dp = [[0.0] * (C + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        o = pb.objets[i - 1]
        p = int(o.poids)
        for c in range(C + 1):
            dp[i][c] = dp[i - 1][c]
            if p <= c:
                cand = dp[i - 1][c - p] + o.valeur
                if cand > dp[i][c]:
                    dp[i][c] = cand
    x, c = [0] * n, C
    for i in range(n, 0, -1):                     # reconstruction
        if dp[i][c] != dp[i - 1][c]:
            x[i - 1] = 1
            c -= int(pb.objets[i - 1].poids)
    return x, dp[n][C]


def solution_exacte_enum(pb: SacADos) -> Tuple[List[int], float]:
    """Enumeration des 2^n solutions (Q1) : seulement pour n <= 20."""
    best_x, best_v = [0] * pb.n, 0.0
    for bits in itertools.product((0, 1), repeat=pb.n):
        if pb.realisable(bits):
            v = pb.valeur_totale(bits)
            if v > best_v:
                best_v, best_x = v, list(bits)
    return best_x, best_v


# ---------------------------------------------------------------- affichage
def afficher_solution(pb: SacADos, x, titre: str):
    noms = [o.nom for o, b in zip(pb.objets, x) if b]
    print(f"  {titre}")
    print(f"    x = {''.join(map(str, x))}   objets = {{{', '.join(noms)}}}")
    print(f"    valeur = {pb.valeur_totale(x):.2f} | "
          f"poids = {pb.poids_total(x):.1f}/{pb.capacite:g} | "
          f"realisable = {pb.realisable(x)}")


def statistiques(pb: SacADos, optimum: float, runs: int, max_iter: int,
                 modele: str):
    succes, cycles = 0, []
    for g in range(runs):
        aco = ACO_SacADos(pb, modele=modele, graine=g)
        _, v = aco.resoudre(max_iter=max_iter, verbose_every=0)
        if abs(v - optimum) < 1e-6:
            succes += 1
            cycles.append(len(aco.historique))
    print(f"  {runs} executions independantes (modele '{modele}') : "
          f"{succes}/{runs} atteignent l'optimum ({100*succes/runs:.0f} %)")
    if cycles:
        print(f"  cycles necessaires (moyenne) : {sum(cycles)/len(cycles):.1f}")


# ------------------------------------------------------------------- main
def instance_demo() -> SacADos:
    data = [("O1", 10, 5), ("O2", 40, 4), ("O3", 30, 6), ("O4", 50, 3),
            ("O5", 35, 5), ("O6", 40, 6), ("O7", 25, 4), ("O8", 12, 2),
            ("O9", 8, 3), ("O10", 20, 5)]
    return SacADos([Objet(n, v, p) for n, v, p in data], capacite=20)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="TD4 Ex.4 : ACO / sac-a-dos")
    ap.add_argument("--modele", choices=["objet", "binaire"], default="objet")
    ap.add_argument("--iterations", type=int, default=100)
    ap.add_argument("--fourmis", type=int, default=None)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=2.0)
    ap.add_argument("--rho", type=float, default=0.15)
    ap.add_argument("--graine", type=int, default=2026)
    ap.add_argument("--runs", type=int, default=20)
    args = ap.parse_args()

    pb = instance_demo()
    print("=" * 74)
    print("TD4 - Exercice 4 : colonie de fourmis pour le sac-a-dos 0/1")
    print("=" * 74)
    print("  objets :  nom  valeur  poids   eta=V/p   d(0->i)=p/V")
    for o in pb.objets:
        print(f"           {o.nom:>4} {o.valeur:7.1f} {o.poids:6.1f}"
              f" {o.densite:9.3f} {1/o.densite:13.4f}")
    print(f"  capacite C = {pb.capacite:g}")
    print(f"\nQ1 : representation binaire de longueur n = {pb.n}")
    print(f"     solutions candidates  = 2^{pb.n} = {nb_solutions_candidates(pb.n)}")
    print(f"     solutions realisables = {nb_solutions_realisables(pb)}")
    print("Q2 : max sum(Vi*xi)  s.c.  sum(pi*xi) <= C,  xi in {0,1}")
    print(f"Q3 : m = {args.fourmis or pb.n} fourmis par cycle (regle m = n)")
    print(f"     alpha={args.alpha}, beta={args.beta}, rho={args.rho}, "
          f"modele='{args.modele}'")
    print("Q4 : d(i->j) = pj/Vj  ->  eta_j = 1/d = Vj/pj")
    print(f"     exemple : d(O1->O4) = {distance_objets(pb, 0, 3):.4f}"
          f" ; d(O4->O1) = {distance_objets(pb, 3, 0):.4f}")
    print(f"     variante euclidienne : d(O1,O4) = "
          f"{distance_objets(pb, 0, 3, 'euclidienne'):.4f}")

    print("\nQ5 : execution de l'ACO")
    aco = ACO_SacADos(pb, alpha=args.alpha, beta=args.beta, rho=args.rho,
                      m=args.fourmis, modele=args.modele, graine=args.graine)
    x_aco, v_aco = aco.resoudre(max_iter=args.iterations, verbose_every=20)
    afficher_solution(pb, x_aco, "Solution ACO :")

    print("\n  Validation par l'optimum EXACT :")
    x_dp, v_dp = solution_exacte_dp(pb)
    afficher_solution(pb, x_dp, "Programmation dynamique O(n*C) :")
    x_en, v_en = solution_exacte_enum(pb)
    print(f"    enumeration des 2^n : valeur = {v_en:.2f} (coherent : "
          f"{abs(v_en - v_dp) < 1e-6})")
    print(f"    ecart ACO / optimum = {v_dp - v_aco:.2f}"
          f"  -> {'OPTIMAL' if abs(v_dp - v_aco) < 1e-6 else 'sous-optimal'}")

    print("\n  Robustesse (l'ACO est stochastique) :")
    statistiques(pb, v_dp, args.runs, args.iterations, args.modele)
    print(f"\n  Complexite : O(T*m*n^2) = O({args.iterations}*"
          f"{args.fourmis or pb.n}*{pb.n}^2)  vs  O(2^n) = {2**pb.n}"
          f" pour l'enumeration")