import csv
import os
import statistics
from ghost_pursuit.grid import generate_map
from ghost_pursuit.simulation import run_chase

DENSITIES = [0.10, 0.20, 0.30]
EPISODES = 30

rows = []
for d in DENSITIES:
    for ep in range(EPISODES):
        grid = generate_map(40, d, seed=100 + int(d * 100) * 100 + ep)
        for algo in ("astar", "bfs"):
            res = run_chase(grid, algorithm=algo, n_ghosts=5, seed=ep)
            rows.append({
                "density": d,
                "episode": ep,
                "algorithm": algo,
                "outcome": res.outcome,
                "ticks": res.ticks,
                "replans": res.replans,
                "total_expanded": res.total_expanded
            })

os.makedirs("results", exist_ok=True)
with open("results/dynamic_results.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

print("=== Dynamic & Adversarial Chase Results (30 Episodes per Density) ===")
for d in DENSITIES:
    for algo in ("astar", "bfs"):
        sub = [r for r in rows if r["density"] == d and r["algorithm"] == algo]
        captures = sum(1 for r in sub if r["outcome"] == "captured")
        avg_ticks = statistics.mean(r["ticks"] for r in sub)
        avg_replans = statistics.mean(r["replans"] for r in sub)
        avg_exp = statistics.mean(r["total_expanded"] for r in sub)
        print(
            f"{int(d*100)}% {algo:5s} | "
            f"Capture: {captures}/{EPISODES} ({captures/EPISODES*100:.1f}%) | "
            f"Ticks: {avg_ticks:.1f} | Replans: {avg_replans:.1f} | "
            f"Expanded: {avg_exp:.0f}"
        )