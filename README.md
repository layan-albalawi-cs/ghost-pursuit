# Ghost Pursuit - A* vs BFS with Five Goal-Based Ghost Agents

CS3081 Artificial Intelligence, Effat University (Fall 2026).
Five goal-based ghosts chase a moving player on connected 40x40 grids
(10 / 20 / 30 % walls). We compare Manhattan-heuristic A* with FIFO BFS
(4-neighbour moves, unit cost).

## Structure
| File | Purpose |
|---|---|
| `ghost_pursuit/grid.py` | Map generator (always connected), neighbours, Manhattan distance |
| `ghost_pursuit/search.py` | `astar` and `bfs`; both return the path and unique expanded states |
| `ghost_pursuit/agents.py` | `GhostAgent`: position, cached path, replan, step |
| `ghost_pursuit/simulation.py` | Chase on a 100 ms tick; player moves every 3rd tick, ghosts every 4th; capture checked before exit; a player/ghost swap of cells in one tick also counts as capture |
| `ghost_pursuit/experiments.py` | Static A*-vs-BFS comparison and five-search latency (p95); writes CSVs |
| `tests/` | Unit tests (path validity, A* = BFS length, unreachable goals, simulation rules) |
| `run_demo.py` | One chase per density with each algorithm |

## Requirements
Python 3.9+ and the standard library only (`requirements.txt` lists nothing to install).

## How to run
```bash
python -m unittest discover -s tests -v          # run tests
python run_demo.py                               # quick chase demo
python -m ghost_pursuit.experiments --maps 100 --pairs 5 --latency-maps 10 --seed 42
```
The last command writes `results/static_results.csv` and `results/latency_results.csv`
and prints mean expansions, reduction vs BFS, path-length agreement and p95 latency.
Use `--maps 5 --latency-maps 2` for a fast trial run. The seed-42 results used for the report were produced on Python 3.12.3 (Linux x86_64), not on the team laptops. Results depend on seed, Python version and hardware.

## Design notes
- **Unique expansions** = states removed from the frontier and processed once (stale heap entries are skipped).
- **Map generation** adds walls one at a time and skips any wall that would disconnect the grid, so 30 % density stays connected.
- **Latency** = wall-clock time of a batch of five searches (one per ghost) after a target update, with a warm-up run and 5 repetitions. It measures search computation only, not rendering.

## AI-assistance disclosure
This code was written with the help of Claude (Anthropic) and reviewed by the team member responsible for it.

## Links

- **Code repository:** https://github.com/layan-albalawi-cs/ghost-pursuit
- **Portfolio website:** https://sail-png.github.io/ghost-pursuit-portfolio/
