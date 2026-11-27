#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TD4 - Exercice 1 : THEOREME DES SCHEMAS (algorithme genetique canonique)
Universite de Sfax - FSS

Population generation 0 :  10001(20)  11100(10)  00011(5)  01110(15)
pc = 0.1 ; pm = 0.01 ; l = 5 ; N = 4
Schemas : H1 = 1****   H2 = 0**10

Le programme :
  1) calcule m, f_bar(H), f_bar, o(H), delta(H) et la borne du theoreme ;
  2) verifie experimentalement par Monte-Carlo (roulette + croisement 1 point
     + mutation) que la borne est bien ... une borne inferieure.
"""
from __future__ import annotations

import random
from typing import Dict, List

# ------------------------------------------------------------------ donnees
POPULATION: Dict[str, float] = {
    "10001": 20.0,
    "11100": 10.0,
    "00011": 5.0,
    "01110": 15.0,
}
PC: float = 0.1          # probabilite de croisement
PM: float = 0.01         # probabilite de mutation par bit
SCHEMAS = ("1****", "0**10")


# ------------------------------------------------- outils sur les schemas
def est_instance(chaine: str, schema: str) -> bool:
    """Une chaine est instance de H si elle coincide sur tous les bits fixes."""
    if len(chaine) != len(schema):
        raise ValueError("chaine et schema de longueurs differentes")
    return all(s == "*" or s == c for c, s in zip(chaine, schema))


def instances(pop: Dict[str, float], schema: str) -> List[str]:
    return [c for c in pop if est_instance(c, schema)]


def ordre(schema: str) -> int:
    """o(H) : nombre de positions fixees."""
    return sum(1 for s in schema if s != "*")


def longueur_definissante(schema: str) -> int:
    """delta(H) : derniere position fixee - premiere position fixee."""
    pos = [i for i, s in enumerate(schema) if s != "*"]
    return pos[-1] - pos[0] if len(pos) >= 2 else 0


def moyenne(vals: List[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


# ------------------------------------------- theoreme des schemas (borne)
def esperance_schema(pop: Dict[str, float], schema: str,
                     pc: float = PC, pm: float = PM,
                     variante: str = "borne") -> dict:
    """E[m(H,t+1)] >= m(H,t) * f_bar(H)/f_bar * [1 - pc*delta/(l-1) - pm*o]."""
    l = len(schema)
    inst = instances(pop, schema)
    m = len(inst)
    f_bar = moyenne(list(pop.values()))
    f_H = moyenne([pop[c] for c in inst])
    o, delta = ordre(schema), longueur_definissante(schema)

    perte_croisement = pc * delta / (l - 1)
    perte_mutation = pm * o
    if variante == "borne":                     # forme du cours (soustractive)
        survie = 1.0 - perte_croisement - perte_mutation
    elif variante == "produit":                 # forme probabiliste exacte
        survie = (1.0 - perte_croisement) * (1.0 - pm) ** o
    else:
        raise ValueError("variante inconnue : " + variante)

    selection = m * f_H / f_bar if f_bar > 0 else 0.0
    return {
        "schema": schema, "l": l, "m": m, "instances": inst,
        "f_bar": f_bar, "f_H": f_H, "o": o, "delta": delta,
        "ratio": (f_H / f_bar) if f_bar else 0.0,
        "perte_croisement": perte_croisement,
        "perte_mutation": perte_mutation,
        "survie": survie,
        "apres_selection": selection,
        "esperance": selection * survie,
    }


def rapport(pop: Dict[str, float], schema: str) -> None:
    r = esperance_schema(pop, schema)
    rp = esperance_schema(pop, schema, variante="produit")
    print(f"\n=== Schema H = {schema} " + "=" * 40)
    print(f"  instances            : {r['instances']}  -> m(H,0) = {r['m']}")
    print(f"  f_bar(H)             : {r['f_H']:.4f}")
    print(f"  f_bar(population)    : {r['f_bar']:.4f}")
    print(f"  ordre o(H)           : {r['o']}")
    print(f"  longueur def. delta  : {r['delta']}   (l-1 = {r['l'] - 1})")
    print(f"  facteur selection    : {r['f_H']:.2f}/{r['f_bar']:.2f} = {r['ratio']:.4f}")
    print(f"  perte croisement     : pc*delta/(l-1) = {r['perte_croisement']:.4f}")
    print(f"  perte mutation       : pm*o(H)        = {r['perte_mutation']:.4f}")
    print(f"  facteur survie       : {r['survie']:.4f}")
    print(f"  apres selection seule: {r['apres_selection']:.4f}")
    print(f"  >> E[m(H,1)] >= {r['m']} * {r['ratio']:.3f} * {r['survie']:.3f}"
          f" = {r['esperance']:.4f}")
    print(f"  (variante produit    : {rp['esperance']:.4f})")


# ------------------------- verification experimentale : 1 generation d'AG
def roulette(pop: Dict[str, float], rng: random.Random) -> str:
    """Selection proportionnelle a l'adaptation (roulette de Goldberg)."""
    total = sum(pop.values())
    tirage, cumul = rng.random() * total, 0.0
    for c, f in pop.items():
        cumul += f
        if cumul >= tirage:
            return c
    return list(pop)[-1]


def croisement(a: str, b: str, pc: float, rng: random.Random):
    """Croisement a un point, applique avec probabilite pc."""
    if rng.random() < pc:
        k = rng.randint(1, len(a) - 1)          # point de coupe dans [1, l-1]
        return a[:k] + b[k:], b[:k] + a[k:]
    return a, b


def mutation(c: str, pm: float, rng: random.Random) -> str:
    """Chaque bit est inverse independamment avec probabilite pm."""
    return "".join(("1" if bit == "0" else "0") if rng.random() < pm else bit
                   for bit in c)


def generation_suivante(pop: Dict[str, float], pc: float, pm: float,
                        rng: random.Random) -> List[str]:
    n = len(pop)
    enfants = [roulette(pop, rng) for _ in range(n)]   # 1) selection
    rng.shuffle(enfants)                              # 2) appariement aleatoire
    for i in range(0, n - 1, 2):
        enfants[i], enfants[i + 1] = croisement(enfants[i], enfants[i + 1], pc, rng)
    return [mutation(c, pm, rng) for c in enfants]      # 3) mutation
    # NB : la fitness des enfants n'est pas necessaire pour COMPTER les
    # instances a la generation 1 (le TD ne definit f que sur 4 chaines).


def monte_carlo(pop, schemas, pc=PC, pm=PM, nb_essais=100_000, graine=42):
    rng = random.Random(graine)
    cumul = {H: 0 for H in schemas}
    for _ in range(nb_essais):
        enfants = generation_suivante(pop, pc, pm, rng)
        for H in schemas:
            cumul[H] += sum(1 for c in enfants if est_instance(c, H))
    return {H: cumul[H] / nb_essais for H in schemas}


# ------------------------------------------------------------------- main
if __name__ == "__main__":
    print("TD4 - Exercice 1 : theoreme des schemas")
    print(f"l = {len(next(iter(POPULATION)))} ; N = {len(POPULATION)} ;"
          f" pc = {PC} ; pm = {PM}")
    print("\nGeneration 0 :")
    for i, (c, f) in enumerate(POPULATION.items(), 1):
        print(f"  {i} : {c}   f = {f:5.1f}")
    print(f"  somme = {sum(POPULATION.values()):.1f} ;"
          f" f_bar = {moyenne(list(POPULATION.values())):.4f}")

    for H in SCHEMAS:
        rapport(POPULATION, H)

    print("\n=== Verification Monte-Carlo (100 000 generations simulees) ===")
    empirique = monte_carlo(POPULATION, SCHEMAS)
    for H in SCHEMAS:
        theo = esperance_schema(POPULATION, H)["esperance"]
        print(f"  H = {H} : borne theorique = {theo:.4f} | "
              f"moyenne simulee = {empirique[H]:.4f}")
    print("  La simulation est >= borne : le theoreme ignore les instances")
    print("  CREEES par le croisement / la mutation (il ne compte que les pertes).")