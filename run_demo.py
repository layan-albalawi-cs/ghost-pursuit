"""Quick demo: one chase per density with each algorithm."""
from ghost_pursuit.grid import generate_map
from ghost_pursuit.simulation import run_chase

for d in (0.10, 0.20, 0.30):
    grid = generate_map(40, d, seed=1)
    for algo in ("astar", "bfs"):
        r = run_chase(grid, algo, seed=7)
        print(f"{int(d*100)}% {algo:5s}: {r.outcome:8s} ticks={r.ticks:4d} "
              f"replans={r.replans:3d} expanded={r.total_expanded}")
