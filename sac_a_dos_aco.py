#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=======================================================================
 TD4 - Exercice 4 : LE PROBLEME DU SAC-A-DOS 0/1 RESOLU PAR COLONIE DE FOURMIS
 Universite de Sfax - Faculte des Sciences de Sfax
=======================================================================
 Q1 : representation binaire x in {0,1}^n  ->  2^n solutions candidates
 Q2 : max sum(Vi*xi)   s.c.  sum(pi*xi) <= C ,  xi in {0,1}
 Q3 : m = n fourmis constructrices (coordination indirecte = stigmergie)
 Q4 : distance d(i->j) = pj/Vj   ==>   heuristique eta_j = 1/d = Vj/pj
 Q5 : ACO = construction probabiliste + evaporation + depot + elitisme

 Validation : glouton (densite), programmation dynamique O(n*C),
              enumeration exhaustive des 2^n (si n <= 16).

 Exemples d'execution :
     python sac_a_dos_aco.py --instance petite --trace
     python sac_a_dos_aco.py --instance piege
     python sac_a_dos_aco.py --instance td --runs 30 --plot
     python sac_a_dos_aco.py --instance aleatoire --n 25 --iterations 200
     python sac_a_dos_aco.py --instance td --modele binaire
=======================================================================
"""
from __future__ import annotations

import argparse
import itertools
import random
import time
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

EPS = 1e-9


# =====================================================================
# 1. MODELISATION DU PROBLEME  (Q1 et Q2)
# =====================================================================
@dataclass(frozen=True)
class Objet:
    nom: str
    valeur: float          # Vi
    poids: int             # pi (entier : permet la DP exacte)

    @property
    def densite(self) -> float:
        """eta_i = Vi/pi : 'valeur par kilo' = heuristique du sac-a-dos."""
        return self.valeur / self.poids


@dataclass
class SacADos:
    objets: List[Objet]
    capacite: int          # C

    @property
    def n(self) -> int:
        return len(self.objets)

    # ---- Q2 : les deux sommes de la formulation mathematique ----
    def poids_total(self, x: Sequence[int]) -> float:
        return sum(o.poids for o, b in zip(self.objets, x) if b)

    def valeur_totale(self, x: Sequence[int]) -> float:
        return sum(o.valeur for o, b in zip(self.objets, x) if b)

    def realisable(self, x: Sequence[int]) -> bool:
        """Contrainte : sum(pi*xi) <= C."""
        return self.poids_total(x) <= self.capacite + EPS

    def vecteur(self, indices) -> List[int]:
        """Passe d'une liste d'indices choisis au chromosome binaire."""
        x = [0] * self.n
        for i in indices:
            x[i] = 1
        return x

    def afficher(self):
        print("   objet | valeur Vi | poids pi | eta=Vi/pi | d(0->i)=pi/Vi")
        print("  -------+-----------+----------+-----------+--------------")
        for o in self.objets:
            print(f"   {o.nom:>5} | {o.valeur:9.1f} | {o.poids:8d} |"
                  f" {o.densite:9.3f} | {1.0 / o.densite:12.4f}")
        print(f"   Capacite du sac C = {self.capacite}")


# ------------------- Q1 : taille de l'espace de recherche ----------------
def nb_candidates(n: int) -> int:
    """2^n vecteurs binaires : chaque objet est present (1) ou absent (0)."""
    return 2 ** n


def nb_realisables(pb: SacADos) -> int:
    """Comptage (DP) des sous-ensembles de poids <= C : cnt[c] = nb de sacs
    de poids exactement c ; parcours DESCENDANT => chaque objet compte 1 fois."""
    C = pb.capacite
    cnt = [0] * (C + 1)
    cnt[0] = 1                                  # le sac vide
    for o in pb.objets:
        for c in range(C, o.poids - 1, -1):
            cnt[c] += cnt[c - o.poids]
    return sum(cnt)


# ------------------- Q4 : distance entre objets --------------------------
def distance(pb: SacADos, i: int, j: int, mode: str = "cout") -> float:
    """(a) cout d'emport oriente : d(i->j) = pj/Vj  ->  eta = 1/d = Vj/pj
       (b) distance de profil symetrique et normalisee (variante arcs)."""
    if mode == "cout":
        return pb.objets[j].poids / pb.objets[j].valeur
    if mode == "euclidienne":
        vmax = max(o.valeur for o in pb.objets)
        dp = (pb.objets[i].poids - pb.objets[j].poids) / pb.capacite
        dv = (pb.objets[i].valeur - pb.objets[j].valeur) / vmax
        return (dp * dp + dv * dv) ** 0.5
    raise ValueError("mode de distance inconnu : " + mode)


# =====================================================================
# 2. METHODES DE REFERENCE (pour PROUVER la qualite de l'ACO)
# =====================================================================
def glouton(pb: SacADos) -> Tuple[List[int], float]:
    """Tri par densite decroissante (egalite : ordre d'entree), puis remplissage.
    Rapide O(n log n) mais MYOPE : aucune garantie d'optimalite."""
    ordre = sorted(range(pb.n), key=lambda i: -pb.objets[i].densite)
    x, reste = [0] * pb.n, pb.capacite
    for i in ordre:
        if pb.objets[i].poids <= reste:
            x[i] = 1
            reste -= pb.objets[i].poids
    return x, pb.valeur_totale(x)


def dp_exact(pb: SacADos) -> Tuple[List[int], float]:
    """Programmation dynamique : dp[i][c] = meilleure valeur avec les i premiers
    objets et une capacite c.  Complexite O(n*C) temps / O(n*C) memoire."""
    n, C = pb.n, pb.capacite
    dp = [[0.0] * (C + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        o = pb.objets[i - 1]
        for c in range(C + 1):
            dp[i][c] = dp[i - 1][c]                       # on ne prend pas Oi
            if o.poids <= c:                              # on prend Oi
                cand = dp[i - 1][c - o.poids] + o.valeur
                if cand > dp[i][c]:
                    dp[i][c] = cand
    x, c = [0] * n, C                                     # reconstruction
    for i in range(n, 0, -1):
        if dp[i][c] != dp[i - 1][c]:
            x[i - 1] = 1
            c -= pb.objets[i - 1].poids
    return x, dp[n][C]


def enumeration(pb: SacADos) -> Tuple[List[int], float]:
    """Exhaustif : les 2^n solutions candidates de la question 1."""
    best_x, best_v = [0] * pb.n, 0.0
    for bits in itertools.product((0, 1), repeat=pb.n):
        if pb.realisable(bits):
            v = pb.valeur_totale(bits)
            if v > best_v:
                best_v, best_x = v, list(bits)
    return best_x, best_v


# =====================================================================
# 3. LA COLONIE DE FOURMIS  (Q3 et Q5)
# =====================================================================
class ColonieFourmis:
    """ACO pour le sac-a-dos.

    modele='objet'   : pheromone tau_i sur les OBJETS. Le sac-a-dos est un
                       probleme de SOUS-ENSEMBLE (l'ordre ne compte pas) :
                       n traces suffisent, pas besoin des n^2 arcs du TSP.
    modele='binaire' : pheromone tau[i][b] sur les DECISIONS (0=laisser,
                       1=prendre), en accord direct avec la representation
                       binaire de la question 1 -> 2n traces.
    """

    def __init__(self, pb: SacADos, alpha: float = 1.0, beta: float = 2.0,
                 rho: float = 0.15, m: Optional[int] = None, Q: float = 1.0,
                 elite: float = 2.0, tau0: float = 1.0,
                 tau_min: float = 0.01, tau_max: float = 10.0,
                 modele: str = "objet", graine: Optional[int] = None):
        self.pb, self.n = pb, pb.n
        self.alpha, self.beta, self.rho = alpha, beta, rho
        self.m = m if m is not None else pb.n          # Q3 : m = n fourmis
        self.Q, self.elite = Q, elite
        self.tau_min, self.tau_max = tau_min, tau_max
        self.modele = modele
        self.rng = random.Random(graine)

        dens = [o.densite for o in pb.objets]
        d_bar = sum(dens) / len(dens)
        if modele == "objet":
            self.tau = [tau0] * self.n                 # memoire collective
            self.eta = dens[:]                         # connaissance a priori
        elif modele == "binaire":
            self.tau = [[tau0, tau0] for _ in range(self.n)]
            # eta[i] = [eta_laisser, eta_prendre] : objet efficace -> prendre
            self.eta = [[d_bar / d, d / d_bar] for d in dens]
        else:
            raise ValueError("modele inconnu : " + modele)

        self.best_x: List[int] = [0] * self.n           # memoire globale S*
        self.best_v: float = 0.0
        self.historique: List[float] = []               # convergence

    # ------------------------------------------------ roulette de choix
    def _roulette(self, items, poids):
        total = sum(poids)
        if total <= 0.0:
            return self.rng.choice(items)
        t, cumul = self.rng.random() * total, 0.0
        for it, p in zip(items, poids):
            cumul += p
            if cumul >= t:
                return it
        return items[-1]

    # ------------------- Q3 : ce que fait UNE fourmi (modele objet) ------
    def construire_objet(self) -> List[int]:
        """Part d'un sac vide et ajoute des objets jusqu'a saturation.
        A chaque pas : ensemble admissible A, puis tirage selon
              p_i = tau_i^alpha * eta_i^beta / sum_{j in A} (...)
        La contrainte de capacite est geree par A : aucune solution non
        realisable n'est jamais produite (pas de penalisation necessaire)."""
        reste = self.pb.capacite
        candidats = set(range(self.n))
        choisis: List[int] = []
        while True:
            admis = [i for i in sorted(candidats)
                     if self.pb.objets[i].poids <= reste + EPS]
            if not admis:                       # sac sature -> fin
                break
            poids = [self.tau[i] ** self.alpha * self.eta[i] ** self.beta
                     for i in admis]
            j = self._roulette(admis, poids)
            choisis.append(j)
            reste -= self.pb.objets[j].poids
            candidats.discard(j)                # 0/1 : jamais deux fois
        return self.pb.vecteur(choisis)

    # ------------------- variante : decisions binaires (Q1) --------------
    def construire_binaire(self) -> List[int]:
        x = [0] * self.n
        reste = self.pb.capacite
        ordre = list(range(self.n))
        self.rng.shuffle(ordre)
        for i in ordre:
            o = self.pb.objets[i]
            if o.poids > reste + EPS:
                continue                        # bit 0 force par la contrainte
            w0 = self.tau[i][0] ** self.alpha * self.eta[i][0] ** self.beta
            w1 = self.tau[i][1] ** self.alpha * self.eta[i][1] ** self.beta
            if self._roulette([0, 1], [w0, w1]) == 1:
                x[i] = 1
                reste -= o.poids
        return x

    # ------------------- Q5 : evaporation + depot + elitisme -------------
    def _maj_pheromone(self, solutions, valeurs):
        ref = max(self.best_v, EPS)
        if self.modele == "objet":
            # (1) EVAPORATION : oubli, evite la stagnation
            self.tau = [t * (1.0 - self.rho) for t in self.tau]
            # (2) DEPOT proportionnel a la qualite (maximisation)
            for x, val in zip(solutions, valeurs):
                gain = self.Q * val / ref
                for i, b in enumerate(x):
                    if b:
                        self.tau[i] += gain
            # (3) RENFORT ELITISTE sur la meilleure solution connue S*
            for i, b in enumerate(self.best_x):
                if b:
                    self.tau[i] += self.Q * self.elite
            # (4) BORNES type MMAS : aucune probabilite ne devient nulle
            self.tau = [min(self.tau_max, max(self.tau_min, t)) for t in self.tau]
        else:
            self.tau = [[t * (1.0 - self.rho) for t in lg] for lg in self.tau]
            for x, val in zip(solutions, valeurs):
                gain = self.Q * val / ref
                for i, b in enumerate(x):
                    self.tau[i][b] += gain
            for i, b in enumerate(self.best_x):
                self.tau[i][b] += self.Q * self.elite
            self.tau = [[min(self.tau_max, max(self.tau_min, t)) for t in lg]
                        for lg in self.tau]

    # ------------------- Q5 : boucle principale --------------------------
    def resoudre(self, max_iter: int = 100, patience: Optional[int] = None,
                 verbose_every: int = 20):
        construire = (self.construire_objet if self.modele == "objet"
                      else self.construire_binaire)
        stagnation = 0
        for t in range(1, max_iter + 1):
            solutions, valeurs, ameliore = [], [], False
            for _ in range(self.m):                    # m fourmis par cycle
                x = construire()
                val = self.pb.valeur_totale(x)
                solutions.append(x)
                valeurs.append(val)
                if val > self.best_v + EPS:            # memoire globale
                    self.best_v, self.best_x = val, x[:]
                    ameliore = True
            self._maj_pheromone(solutions, valeurs)
            self.historique.append(self.best_v)
            stagnation = 0 if ameliore else stagnation + 1
            if verbose_every and (t == 1 or ameliore or t % verbose_every == 0):
                print(f"   cycle {t:4d} | V* = {self.best_v:9.2f} | "
                      f"poids = {self.pb.poids_total(self.best_x):5.1f}"
                      f"/{self.pb.capacite}")
            if patience and stagnation >= patience:
                print(f"   arret au cycle {t} : stagnation")
                break
        return self.best_x, self.best_v


# =====================================================================
# 4. DEMONSTRATIONS PEDAGOGIQUES (trace chiffre par chiffre)
# =====================================================================
def demo_trace_fourmi(pb: SacADos, chemin: Sequence[str],
                      alpha: float = 1.0, beta: float = 2.0):
    """Deroule UNE construction en affichant, a chaque pas, l'ensemble
    admissible et les probabilites de choix (tau initial = 1)."""
    print("\n  --- TRACE D'UNE FOURMI (tau_i = 1, alpha=%.1f, beta=%.1f) ---"
          % (alpha, beta))
    tau = [1.0] * pb.n
    reste, choisis, pas = pb.capacite, [], 0
    while True:
        admis = [i for i in range(pb.n)
                 if i not in choisis and pb.objets[i].poids <= reste + EPS]
        if not admis:
            print("   ensemble admissible vide -> la fourmi s'arrete")
            break
        pas += 1
        poids = [tau[i] ** alpha * pb.objets[i].densite ** beta for i in admis]
        total = sum(poids)
        print(f"\n   pas {pas} : capacite restante R = {reste}")
        print("      objet |  tau |    eta | tau^a*eta^b |   p_i")
        for i, w in zip(admis, poids):
            o = pb.objets[i]
            print(f"      {o.nom:>5} | {tau[i]:4.2f} | {o.densite:6.3f} |"
                  f" {w:11.3f} | {w / total:7.4f}")
        # choix impose pour la demonstration (s'il est admissible)
        cible = None
        if pas - 1 < len(chemin):
            for i in admis:
                if pb.objets[i].nom == chemin[pas - 1]:
                    cible = i
        j = cible if cible is not None else admis[0]
        print(f"      -> tirage : {pb.objets[j].nom} "
              f"(v={pb.objets[j].valeur:g}, p={pb.objets[j].poids})")
        choisis.append(j)
        reste -= pb.objets[j].poids
    x = pb.vecteur(choisis)
    print(f"\n   solution construite : x = {''.join(map(str, x))} ; "
          f"valeur = {pb.valeur_totale(x):g} ; poids = {pb.poids_total(x):g}")
    return x


def demo_pheromone(pb: SacADos, x: Sequence[int], alpha: float = 1.0,
                   beta: float = 2.0, rho: float = 0.15,
                   Q: float = 1.0, elite: float = 2.0):
    """Montre l'effet d'un depot (fourmi = meilleure solution) sur tau,
    puis sur les probabilites du PREMIER choix de la fourmi suivante."""
    tau = [1.0] * pb.n
    print("\n  --- MISE A JOUR DE LA PHEROMONE (1 fourmi + elitisme) ---")
    print(f"   tau initial                : {[round(t, 3) for t in tau]}")
    tau = [t * (1.0 - rho) for t in tau]
    print(f"   apres evaporation (rho={rho}) : {[round(t, 3) for t in tau]}")
    for i, b in enumerate(x):
        if b:
            tau[i] += Q * 1.0            # val/V* = 1 : fourmi optimale
    print(f"   apres depot (Q*V/V*={Q:g})   : {[round(t, 3) for t in tau]}")
    for i, b in enumerate(x):
        if b:
            tau[i] += Q * elite
    print(f"   apres elitiste (+{Q * elite:g})     : {[round(t, 3) for t in tau]}")
    w = [tau[i] ** alpha * pb.objets[i].densite ** beta for i in range(pb.n)]
    tot = sum(w)
    print("   nouvelles probabilites du 1er choix :")
    for i, o in enumerate(pb.objets):
        print(f"      {o.nom:>5} : {w[i] / tot:7.4f}")


# =====================================================================
# 5. OUTILS D'ANALYSE
# =====================================================================
def afficher_solution(pb: SacADos, x, titre: str):
    noms = [o.nom for o, b in zip(pb.objets, x) if b]
    print(f"   {titre}")
    print(f"      x = {''.join(map(str, x))}   sac = {{{', '.join(noms)}}}")
    print(f"      valeur = {pb.valeur_totale(x):.2f} | "
          f"poids = {pb.poids_total(x):g}/{pb.capacite} | "
          f"realisable = {pb.realisable(x)}")


def statistiques(pb: SacADos, optimum: float, runs: int, max_iter: int,
                 modele: str, alpha: float, beta: float, rho: float):
    succes, cycles = 0, []
    for g in range(runs):
        aco = ColonieFourmis(pb, alpha=alpha, beta=beta, rho=rho,
                             modele=modele, graine=g)
        _, v = aco.resoudre(max_iter=max_iter, verbose_every=0)
        if abs(v - optimum) < 1e-6:
            succes += 1
            for k, val in enumerate(aco.historique, 1):
                if abs(val - optimum) < 1e-6:
                    cycles.append(k)
                    break
    print(f"   {runs} executions independantes : {succes}/{runs} atteignent "
          f"l'optimum ({100.0 * succes / runs:.0f} %)")
    if cycles:
        print(f"   cycle d'obtention de l'optimum : min={min(cycles)}, "
              f"moyen={sum(cycles) / len(cycles):.1f}, max={max(cycles)}")


def tracer(aco: ColonieFourmis, pb: SacADos, optimum: float):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("   (matplotlib absent : graphes non affiches)")
        return
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(range(1, len(aco.historique) + 1), aco.historique, lw=2)
    ax[0].axhline(optimum, ls="--", color="red", label=f"optimum = {optimum:g}")
    ax[0].set_xlabel("cycle"); ax[0].set_ylabel("meilleure valeur V*")
    ax[0].set_title("Convergence de la colonie"); ax[0].legend(); ax[0].grid(True)

    if aco.modele == "objet":
        noms = [o.nom for o in pb.objets]
        couleurs = ["green" if b else "gray" for b in aco.best_x]
        ax[1].bar(noms, aco.tau, color=couleurs)
        ax[1].set_ylabel("pheromone finale tau_i")
        ax[1].set_title("Apprentissage : objets retenus (vert)")
        ax[1].grid(True, axis="y")
    plt.tight_layout(); plt.show()


# =====================================================================
# 6. JEUX DE DONNEES
# =====================================================================
def instance_petite() -> SacADos:
    """n=5, C=8 : 2^5=32 candidates, 19 realisables, optimum 47 = {A,D,E}."""
    return SacADos([Objet("A", 12, 2), Objet("B", 20, 4), Objet("C", 15, 3),
                    Objet("D", 25, 5), Objet("E", 10, 1)], 8)


def instance_piege() -> SacADos:
    """Piege classique pour le glouton : densite de A maximale mais
    glouton = 61 alors que l'optimum = 100 ({B,C})."""
    return SacADos([Objet("A", 61, 6), Objet("B", 50, 5),
                    Objet("C", 50, 5)], 10)


def instance_td() -> SacADos:
    """n=10, C=20 : optimum 177 = {O2,O4,O5,O6,O8}, sac sature 20/20."""
    data = [("O1", 10, 5), ("O2", 40, 4), ("O3", 30, 6), ("O4", 50, 3),
            ("O5", 35, 5), ("O6", 40, 6), ("O7", 25, 4), ("O8", 12, 2),
            ("O9", 8, 3), ("O10", 20, 5)]
    return SacADos([Objet(n, v, p) for n, v, p in data], 20)


def instance_aleatoire(n: int = 25, graine: int = 7) -> SacADos:
    rng = random.Random(graine)
    objets = [Objet(f"O{i + 1}", rng.randint(5, 60), rng.randint(1, 20))
              for i in range(n)]
    C = int(0.4 * sum(o.poids for o in objets))     # sac ~40% du poids total
    return SacADos(objets, C)


# =====================================================================
# 7. PROGRAMME PRINCIPAL
# =====================================================================
def main():
    ap = argparse.ArgumentParser(description="Sac-a-dos 0/1 par colonie de fourmis")
    ap.add_argument("--instance", choices=["petite", "piege", "td", "aleatoire"],
                    default="td")
    ap.add_argument("--n", type=int, default=25, help="n pour --instance aleatoire")
    ap.add_argument("--modele", choices=["objet", "binaire"], default="objet")
    ap.add_argument("--iterations", type=int, default=100)
    ap.add_argument("--fourmis", type=int, default=None)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=2.0)
    ap.add_argument("--rho", type=float, default=0.15)
    ap.add_argument("--graine", type=int, default=2026)
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--plot", action="store_true")
    args = ap.parse_args()

    pb = {"petite": instance_petite, "piege": instance_piege,
          "td": instance_td,
          "aleatoire": lambda: instance_aleatoire(args.n)}[args.instance]()

    print("=" * 72)
    print(" SAC-A-DOS 0/1 PAR COLONIE DE FOURMIS (ACO) - TD4 Exercice 4")
    print("=" * 72)
    pb.afficher()

    print(f"\nQ1) representation binaire de longueur n = {pb.n}")
    print(f"    solutions candidates  = 2^{pb.n} = {nb_candidates(pb.n):,}")
    print(f"    solutions realisables = {nb_realisables(pb):,}")
    print("Q2) max sum(Vi*xi)  s.c.  sum(pi*xi) <= C,  xi in {0,1}")
    m = args.fourmis or pb.n
    print(f"Q3) m = {m} fourmis/cycle (regle m = n) ; alpha={args.alpha}, "
          f"beta={args.beta}, rho={args.rho}, modele='{args.modele}'")
    print("Q4) d(i->j) = pj/Vj  =>  eta_j = 1/d = Vj/pj")
    if pb.n >= 4:
        print(f"    d(O1->O4)={distance(pb, 0, 3):.4f} ; "
              f"d(O4->O1)={distance(pb, 3, 0):.4f} ; "
              f"euclidienne d(O1,O4)={distance(pb, 0, 3, 'euclidienne'):.4f}")

    if args.trace:
        chemin = ["E", "D", "A"] if args.instance == "petite" else \
                 [o.nom for o in sorted(pb.objets, key=lambda o: -o.densite)][:3]
        x_demo = demo_trace_fourmi(pb, chemin, args.alpha, args.beta)
        demo_pheromone(pb, x_demo, args.alpha, args.beta, args.rho)

    print("\nQ5) EXECUTION DE L'ALGORITHME ACO")
    aco = ColonieFourmis(pb, alpha=args.alpha, beta=args.beta, rho=args.rho,
                         m=args.fourmis, modele=args.modele, graine=args.graine)
    t0 = time.perf_counter()
    x_aco, v_aco = aco.resoudre(max_iter=args.iterations, verbose_every=20)
    t_aco = time.perf_counter() - t0
    afficher_solution(pb, x_aco, "Solution ACO :")
    print(f"      temps = {t_aco * 1000:.1f} ms ; cycles = {len(aco.historique)}")
    if aco.modele == "objet":
        print("      pheromone finale : " +
              ", ".join(f"{o.nom}={t:.2f}" for o, t in zip(pb.objets, aco.tau)))

    print("\n VALIDATION PAR DES METHODES DE REFERENCE")
    x_g, v_g = glouton(pb)
    afficher_solution(pb, x_g, "Glouton (densite decroissante) O(n log n) :")
    t0 = time.perf_counter(); x_dp, v_dp = dp_exact(pb); t_dp = time.perf_counter() - t0
    afficher_solution(pb, x_dp, f"DP exacte O(n*C)={pb.n * pb.capacite} cases "
                                f"({t_dp * 1000:.1f} ms) :")
    if pb.n <= 16:
        t0 = time.perf_counter(); x_e, v_e = enumeration(pb)
        t_e = time.perf_counter() - t0
        print(f"   Enumeration des 2^n = {nb_candidates(pb.n):,} solutions : "
              f"valeur = {v_e:.2f} ({t_e * 1000:.1f} ms) "
              f"[coherent avec DP : {abs(v_e - v_dp) < 1e-6}]")
    else:
        print(f"   Enumeration 2^{pb.n} = {nb_candidates(pb.n):.3e} : "
              f"infaisable (c'est tout l'interet de l'ACO)")

    print(f"\n   ecart glouton/optimum = {v_dp - v_g:.2f}"
          f"  ({100 * (v_dp - v_g) / max(v_dp, EPS):.1f} %)")
    print(f"   ecart ACO/optimum     = {v_dp - v_aco:.2f}"
          f"  -> {'OPTIMAL' if abs(v_dp - v_aco) < 1e-6 else 'SOUS-OPTIMAL'}")

    print("\n ROBUSTESSE (l'ACO est stochastique)")
    statistiques(pb, v_dp, args.runs, args.iterations, args.modele,
                 args.alpha, args.beta, args.rho)
    print(f"\n COMPLEXITE : ACO = O(T*m*n^2) = O({args.iterations}*{m}*{pb.n}^2)"
          f" | DP = O(n*C) = {pb.n * pb.capacite}"
          f" | exhaustif = O(2^n) = {nb_candidates(pb.n):.3e}")
    if args.plot:
        tracer(aco, pb, v_dp)


if __name__ == "__main__":
    main()