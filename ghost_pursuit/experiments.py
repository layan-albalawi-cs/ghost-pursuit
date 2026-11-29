"""Experiments: static A*-vs-BFS comparison and five-search replanning latency.

Usage:  python -m ghost_pursuit.experiments --maps 100 --pairs 5 --seed 42
Writes results/static_results.csv and results/latency_results.csv.
"""
import argparse
import csv
import os
import random
import statistics
import time

from .grid import generate_map, open_cells
from .search import astar, bfs

DENSITIES = [0.10, 0.20, 0.30]


def static_comparison(maps_per_density, pairs_per_map, seed):
    rows = []
    for d in DENSITIES:
        for m in range(maps_per_density):
            grid = generate_map(40, d, seed=seed + int(d * 1000) * 100000 + m)
            rng = random.Random(seed + m)
            cells = open_cells(grid)
            for p in range(pairs_per_map):
                s, g = rng.sample(cells, 2)
                a, b = astar(grid, s, g), bfs(grid, s, g)
                rows.append({"density": d, "map": m, "pair": p,
                             "astar_len": a.length, "bfs_len": b.length,
                             "astar_expanded": a.expanded, "bfs_expanded": b.expanded,
                             "match": a.length == b.length})
    return rows


def latency_comparison(maps_per_density, seed, updates_per_map=10, repeats=5):
    """Time a batch of 5 searches (one per ghost) after each target update."""
    rows = []
    for d in DENSITIES:
        for m in range(maps_per_density):
            grid = generate_map(40, d, seed=seed + int(d * 1000) * 100000 + m)
            rng = random.Random(seed + m)
            cells = open_cells(grid)
            for u in range(updates_per_map):
                ghosts = rng.sample(cells, 5)
                target = rng.choice(cells)
                for name, fn in (("astar", astar), ("bfs", bfs)):
                    fn(grid, ghosts[0], target)  # warm-up
                    for _ in range(repeats):
                        t0 = time.perf_counter()
                        for gp in ghosts:
                            fn(grid, gp, target)
                        ms = (time.perf_counter() - t0) * 1000
                        rows.append({"density": d, "map": m, "update": u,
                                     "algorithm": name, "batch_ms": ms})
    return rows


def p95(values):
    return statistics.quantiles(values, n=100)[94]


def write_csv(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps", type=int, default=100, help="maps per density")
    ap.add_argument("--pairs", type=int, default=5, help="start-goal pairs per map")
    ap.add_argument("--latency-maps", type=int, default=10, help="maps per density for the latency test")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    static = static_comparison(args.maps, args.pairs, args.seed)
    write_csv(os.path.join(args.out, "static_results.csv"), static)
    print("Static comparison (A* vs BFS)")
    for d in DENSITIES:
        r = [x for x in static if x["density"] == d]
        ea = statistics.mean(x["astar_expanded"] for x in r)
        eb = statistics.mean(x["bfs_expanded"] for x in r)
        ok = all(x["match"] for x in r)
        print(f"  {int(d*100)}%: A*={ea:.2f}  BFS={eb:.2f}  reduction={100*(1-ea/eb):.2f}%  "
              f"lengths match: {ok}  (n={len(r)})")

    lat = latency_comparison(args.latency_maps, args.seed)
    write_csv(os.path.join(args.out, "latency_results.csv"), lat)
    print("Five-search batch latency p95 (ms)")
    for d in DENSITIES:
        for name in ("astar", "bfs"):
            v = [x["batch_ms"] for x in lat if x["density"] == d and x["algorithm"] == name]
            print(f"  {int(d*100)}% {name}: {p95(v):.4f}")


if __name__ == "__main__":
    main()
