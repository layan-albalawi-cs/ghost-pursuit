# Ghost Pursuit — A* vs BFS with Five Goal-Based Ghost Agents

CS3081 Artificial Intelligence, Effat University (Fall 2026).

## Setup and reproduction

Python 3.9+ for the core; pandas and matplotlib for plotting and the unified runner. Run from the repository root:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python run_demo.py
python -u -m ghost_pursuit.run_all_unified
```

The unified command regenerates four CSV datasets and five figures, overwriting existing outputs. Timing will vary with hardware, runtime and load. To regenerate all five plots from existing CSVs without overwriting measurements:

```bash
python generate_plots.py
```

## Implementation and experimental setup

- `grid.py`, `search.py`, `agents.py`, `simulation.py`, and `experiments.py` in `ghost_pursuit/` implement connected maps, A*/BFS, ghost agents, baseline pursuit and benchmarks.
- `ghost_pursuit/run_all_unified.py` is the canonical experiment runner. `run_dynamic_experiments.py` is a legacy baseline-only runner; use the unified command for the final results.
- Connected 40×40 four-neighbour grids; unit costs; 10%, 20%, 30% walls. 100 ms logical clock; player moves every 3 ticks and five ghosts every 4 ticks (33.3% higher player movement rate). Replan all ghosts on player movement. Capture precedes exit, including same-tick cell swaps.
- Static: 100 maps × 5 pairs × 3 densities = 1,500 paired trials; map seed = 42 + int(d * 1000) * 100000 + m; pair seed = 42 + m.
- Latency: 10 maps × 10 updates × 5 repetitions × 3 densities × 2 algorithms = 3,000 measurements; seed 42; each batch is five sequential searches, not full-system latency.
- Dynamic: 30 episodes × 3 densities × 2 algorithms = 180 runs; map seed = 100 + int(d * 100) * 100 + ep; episode seed = ep.
- Adversarial: 30 episodes × 3 densities × 2 player modes × 2 policies × 2 algorithms = 720 runs; map seed = 1000 + int(d * 100) * 100 + ep; episode seed = ep. Both suites use five ghosts and a 2,000-tick limit.
- Scripted player follows a BFS shortest path to the exit; evasive player scores legal adjacent cells by ghost proximity and Manhattan exit distance, with seeded random noise. Direct ghosts target the current player position. Hybrid assigns two ghosts predictive targets when sufficiently distant (four-step scripted-route lookahead or exit-directed candidate for evasive mode); three pursue directly.
- Original timing benchmark reported Python 3.12.3/Linux x86_64. Member 3 reported Python 3.13/Windows 11 for the replacement run; exact patch version and hardware remain unverified. Do not mix timing datasets.

## Results from committed CSV files

All 1,500 paired static trials matched shortest-path lengths.

| Density | A* mean nodes | BFS mean nodes | Reduction |
|---|---:|---:|---:|
| 10% | 162.43 | 706.44 | 77.01% |
| 20% | 133.71 | 637.40 | 79.02% |
| 30% | 157.37 | 546.71 | 71.22% |

Five-search batch latency, p95 calculated with `statistics.quantiles(values, n=100)[94]` (exclusive convention):

| Density | A* p95 ms | BFS p95 ms | A* mean ms | BFS mean ms |
|---|---:|---:|---:|---:|
| 10% | 2.6679 | 5.2978 | 1.2415 | 3.1089 |
| 20% | 2.2376 | 4.5056 | 1.1071 | 2.7483 |
| 30% | 1.8601 | 3.4540 | 0.9409 | 2.1205 |

Baseline captures per 30 episodes:

| Density | A* | BFS | A* mean expanded | BFS mean expanded |
|---|---:|---:|---:|---:|
| 10% | 14 | 14 | 9,147 | 48,572 |
| 20% | 15 | 16 | 7,936 | 47,030 |
| 30% | 14 | 15 | 11,660 | 45,401 |

Adversarial captures per 30 episodes:

| Density | Player | Direct A* | Direct BFS | Hybrid A* | Hybrid BFS |
|---|---|---:|---:|---:|---:|
| 10% | Scripted | 15 | 14 | 17 | 17 |
| 10% | Evasive | 14 | 15 | 14 | 15 |
| 20% | Scripted | 12 | 13 | 13 | 14 |
| 20% | Evasive | 21 | 22 | 21 | 21 |
| 30% | Scripted | 21 | 21 | 21 | 21 |
| 30% | Evasive | 27 | 27 | 27 | 27 |

All remaining episodes escaped; no timeouts in the committed baseline or adversarial data. A* reduces search work; capture counts differ by at most one per configuration. Hybrid improves some scripted-player outcomes, but is not universally superior. Capture-only duration and all-episode duration are separate metrics. Equal-cost tie-breaking is a possible explanation of outcome differences, not an independently tested mechanism.

Four CSVs contain 5,400 records in total (static trials are paired comparisons). Figures in `results/plots/`: `node_expansions.png`, `p95_latency.png`, `execution_time.png`, `capture_rate.png`, `capture_rate_720.png`.

## Limitations

Static grid, full observability, greedy single-step evasion, independent ghost planning with heuristic predictive targeting rather than full multi-agent coordination, and full replanning instead of incremental search. Capture rates are descriptive for sampled seeds; no causal mechanism or statistical significance is established. Search-batch latency below 100 ms does not establish full-system real-time performance.

## AI-assistance disclosure

The earlier core README reported Claude (Anthropic) assistance. Subsequent experiment-script maintenance, reproducibility, documentation and regression tests received ChatGPT assistance. Reported statistics are calculated from actual committed CSVs, not invented by an LLM. Team members must review the code and documentation, verify actual individual contributions, and comply with the course's 25% maximum AI-generated content policy before submitting. This disclosure is not a certification of compliance.
