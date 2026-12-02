import csv
import os
import random
import statistics
import time

import matplotlib.pyplot as plt
import pandas as pd

from ghost_pursuit.agents import GhostAgent
from ghost_pursuit.experiments import latency_comparison, p95, static_comparison
from ghost_pursuit.grid import generate_map, manhattan, open_cells
from ghost_pursuit.search import ALGORITHMS
from ghost_pursuit.simulation import GHOST_EVERY, PLAYER_EVERY, run_chase


def caught(player_prev, player_now, ghost_prev, ghost_now) -> bool:
    if ghost_now == player_now:
        return True
    return ghost_now == player_prev and ghost_prev == player_now

DENSITIES = [0.10, 0.20, 0.30]
BASE_EPISODES = 30
ADV_EPISODES = 30  # 30 * 3 densities * 2 player_modes * 2 policies * 2 algos = 720 runs


def write_csv(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def evasive_step(grid, player, exit_cell, ghosts, rng):
    """Evasive player: maximizes distance from nearest ghost when threatened (dist <= 6) while progressing to exit."""
    r, c = player
    n = len(grid)
    candidates = []
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nr, nc = r + dr, c + dc
        if 0 <= nr < n and 0 <= nc < n and grid[nr][nc] == 0:
            nxt = (nr, nc)
            min_ghost_dist = min(manhattan(nxt, g.pos) for g in ghosts)
            exit_dist = manhattan(nxt, exit_cell)
            if min_ghost_dist <= 6:
                score = (min_ghost_dist * 2.0) - exit_dist + rng.uniform(-0.1, 0.1)
            else:
                score = -exit_dist + rng.uniform(-0.1, 0.1)
            candidates.append((score, nxt))
    if not candidates:
        return player
    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][1]


def run_adversarial_episode(
    grid,
    algorithm="astar",
    policy="direct",
    player_mode="scripted",
    n_ghosts=5,
    seed=None,
    max_ticks=2000,
):
    rng = random.Random(seed)
    cells = open_cells(grid)
    rng.shuffle(cells)
    player = cells.pop()
    exit_cell = cells.pop()
    ghosts = [GhostAgent(cells.pop(), algorithm) for _ in range(n_ghosts)]

    player_path = ALGORITHMS["bfs"](grid, player, exit_cell).path
    idx = 0
    replans = 0
    expanded = 0

    def get_target(ghost_idx, current_player, current_idx):
        if policy == "direct":
            return current_player
        if ghost_idx < 2 and manhattan(ghosts[ghost_idx].pos, current_player) > 4:
            if player_mode == "scripted" and current_idx < len(player_path) - 1:
                lookahead = min(current_idx + 4, len(player_path) - 1)
                return player_path[lookahead]
            dr = 2 if exit_cell[0] > current_player[0] else (-2 if exit_cell[0] < current_player[0] else 0)
            dc = 2 if exit_cell[1] > current_player[1] else (-2 if exit_cell[1] < current_player[1] else 0)
            step_r = max(0, min(len(grid) - 1, current_player[0] + dr))
            step_c = max(0, min(len(grid) - 1, current_player[1] + dc))
            if grid[step_r][step_c] == 0:
                return (step_r, step_c)
        return current_player

    for i, g in enumerate(ghosts):
        g.plan(grid, get_target(i, player, idx))
        expanded += g.last_expanded
    replans += 1

    for tick in range(1, max_ticks + 1):
        moved = False
        player_prev = player
        ghost_prev = [g.pos for g in ghosts]

        if tick % PLAYER_EVERY == 0:
            if player_mode == "scripted":
                if idx < len(player_path) - 1:
                    idx += 1
                    player = player_path[idx]
                    moved = True
            else:
                nxt = evasive_step(grid, player, exit_cell, ghosts, rng)
                if nxt != player:
                    player = nxt
                    moved = True

        if tick % GHOST_EVERY == 0:
            for g in ghosts:
                g.step()

        if moved:
            for i, g in enumerate(ghosts):
                g.plan(grid, get_target(i, player, idx))
                expanded += g.last_expanded
            replans += 1

        if any(caught(player_prev, player, gp, g.pos) for g, gp in zip(ghosts, ghost_prev)):
            return "captured", tick, replans, expanded
        if player == exit_cell:
            return "escaped", tick, replans, expanded

    return "timeout", max_ticks, replans, expanded


def generate_all_five_plots():
    os.makedirs("results/plots", exist_ok=True)
    labels = ["10% Obstacles", "20% Obstacles", "30% Obstacles"]
    x = range(len(labels))
    width = 0.35

    # 1. Static Node Expansions
    st = pd.read_csv("results/static_results.csv")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    a_exp = [st[st["density"] == d]["astar_expanded"].mean() for d in DENSITIES]
    b_exp = [st[st["density"] == d]["bfs_expanded"].mean() for d in DENSITIES]
    ax.bar([i - width / 2 for i in x], a_exp, width, label="A*", color="#2ecc71")
    ax.bar([i + width / 2 for i in x], b_exp, width, label="BFS", color="#e67e22")
    ax.set_ylabel("Mean Unique Expanded Nodes")
    ax.set_title("Static Pathfinding: Mean Expanded Nodes (A* vs BFS)")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend()
    plt.tight_layout()
    plt.savefig("results/plots/node_expansions.png", dpi=300)
    plt.close()

    # 2 & 3. Latency (p95 using Layan's statistics.quantiles & Mean Execution Time)
    lt = pd.read_csv("results/latency_results.csv")
    a_p95 = [p95(lt[(lt["density"] == d) & (lt["algorithm"] == "astar")]["batch_ms"].tolist()) for d in DENSITIES]
    b_p95 = [p95(lt[(lt["density"] == d) & (lt["algorithm"] == "bfs")]["batch_ms"].tolist()) for d in DENSITIES]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar([i - width / 2 for i in x], a_p95, width, label="A*", color="#3498db")
    ax.bar([i + width / 2 for i in x], b_p95, width, label="BFS", color="#e67e22")
    ax.set_ylabel("p95 Batch Latency (ms)")
    ax.set_title("5-Ghost Replanning p95 Latency (statistics.quantiles)")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend()
    plt.tight_layout()
    plt.savefig("results/plots/p95_latency.png", dpi=300)
    plt.close()

    a_mean = [lt[(lt["density"] == d) & (lt["algorithm"] == "astar")]["batch_ms"].mean() for d in DENSITIES]
    b_mean = [lt[(lt["density"] == d) & (lt["algorithm"] == "bfs")]["batch_ms"].mean() for d in DENSITIES]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar([i - width / 2 for i in x], a_mean, width, label="A*", color="#3498db")
    ax.bar([i + width / 2 for i in x], b_mean, width, label="BFS", color="#e67e22")
    ax.set_ylabel("Mean Execution Time (ms)")
    ax.set_title("Mean Execution Time (5 Ghosts): A* vs BFS")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend()
    plt.tight_layout()
    plt.savefig("results/plots/execution_time.png", dpi=300)
    plt.close()

    # 4. 180-Run Baseline Capture Rate
    dy = pd.read_csv("results/dynamic_results.csv")
    dy["cap"] = (dy["outcome"] == "captured").astype(int)
    a_cap = [dy[(dy["density"] == d) & (dy["algorithm"] == "astar")]["cap"].mean() * 100 for d in DENSITIES]
    b_cap = [dy[(dy["density"] == d) & (dy["algorithm"] == "bfs")]["cap"].mean() * 100 for d in DENSITIES]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar([i - width / 2 for i in x], a_cap, width, label="A*", color="#2ecc71")
    ax.bar([i + width / 2 for i in x], b_cap, width, label="BFS", color="#3498db")
    ax.set_ylabel("Capture Rate (%)")
    ax.set_title("Dynamic Baseline Pursuit (180 Runs): Capture Rate")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 80)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend()
    plt.tight_layout()
    plt.savefig("results/plots/capture_rate.png", dpi=300)
    plt.close()

    # 5. 720-Run Adversarial Comparison (Scripted vs Evasive | Direct vs Hybrid | A* vs BFS)
    adv = pd.read_csv("results/adversarial_720_results.csv")
    adv["cap"] = (adv["outcome"] == "captured").astype(int)
    summary = adv.groupby(["density", "player_mode", "policy", "algorithm"], as_index=False).agg(
        capture_rate=("cap", lambda s: s.mean() * 100.0)
    )
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    configs = [
        ("direct", "astar", "Direct - A*", "#2ecc71"),
        ("direct", "bfs", "Direct - BFS", "#27ae60"),
        ("hybrid", "astar", "Hybrid - A*", "#3498db"),
        ("hybrid", "bfs", "Hybrid - BFS", "#e67e22"),
    ]
    w4 = 0.2
    for ax, p_mode, title in zip(
        axes,
        ["scripted", "evasive"],
        ["Scripted Player (360 Runs)", "Evasive Player (360 Runs)"],
    ):
        for idx, (pol, alg, label, color) in enumerate(configs):
            vals = [
                summary[
                    (summary["density"] == d)
                    & (summary["player_mode"] == p_mode)
                    & (summary["policy"] == pol)
                    & (summary["algorithm"] == alg)
                ]["capture_rate"].values[0]
                for d in DENSITIES
            ]
            offset = (idx - 1.5) * w4
            rects = ax.bar([i + offset for i in x], vals, w4, label=label, color=color)
            for r in rects:
                h = r.get_height()
                ax.annotate(
                    f"{h:.1f}%",
                    xy=(r.get_x() + r.get_width() / 2, h),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=7,
                )
        ax.set_title(title)
        ax.set_xticks(list(x))
        ax.set_xticklabels(labels)
        ax.set_ylim(0, 95)
        ax.grid(axis="y", linestyle="--", alpha=0.5)

    axes[0].set_ylabel("Capture Rate (%)")
    axes[1].legend(loc="upper right", fontsize=8)
    fig.suptitle("720 Adversarial Runs: Scripted vs. Evasive Player & Direct vs. Hybrid Pursuit", fontsize=12)
    plt.tight_layout()
    plt.savefig("results/plots/capture_rate_720.png", dpi=300)
    plt.close()


def main():
    t_start = time.perf_counter()

    # 1. Static & Latency (Layan's exact functions & quantiles p95)
    print("=== [1/4] Running Static (1,500) & Latency (3,000) Benchmarks ===", flush=True)
    static_rows = static_comparison(maps_per_density=100, pairs_per_map=5, seed=42)
    write_csv("results/static_results.csv", static_rows)
    for d in DENSITIES:
        r = [x for x in static_rows if x["density"] == d]
        ea = statistics.mean(x["astar_expanded"] for x in r)
        eb = statistics.mean(x["bfs_expanded"] for x in r)
        print(f"  Static {int(d*100)}%: A*={ea:.2f} | BFS={eb:.2f} | Red={100*(1-ea/eb):.2f}% | Match={all(x['match'] for x in r)}", flush=True)

    lat_rows = latency_comparison(maps_per_density=10, seed=42)
    write_csv("results/latency_results.csv", lat_rows)
    for d in DENSITIES:
        for name in ("astar", "bfs"):
            v = [x["batch_ms"] for x in lat_rows if x["density"] == d and x["algorithm"] == name]
            print(f"  Latency {int(d*100)}% {name:5s}: p95={p95(v):.4f} ms | mean={statistics.mean(v):.4f} ms", flush=True)

    # 2. Dynamic 180-Run Baseline (Fixed print indentation + Cap/Esc/Tout + CapTicks vs AllTicks)
    print("\n=== [2/4] Running Dynamic Baseline Pursuit (180 Runs) ===", flush=True)
    dyn_rows = []
    for d in DENSITIES:
        for ep in range(BASE_EPISODES):
            map_seed = 100 + int(d * 100) * 100 + ep
            grid = generate_map(40, d, seed=map_seed)
            for algo in ("astar", "bfs"):
                res = run_chase(grid, algorithm=algo, n_ghosts=5, seed=ep)
                dyn_rows.append({
                    "density": d,
                    "episode": ep,
                    "map_seed": map_seed,
                    "algorithm": algo,
                    "outcome": res.outcome,
                    "ticks": res.ticks,
                    "replans": res.replans,
                    "total_expanded": res.total_expanded,
                })
    write_csv("results/dynamic_results.csv", dyn_rows)
    for d in DENSITIES:
        for algo in ("astar", "bfs"):
            sub = [r for r in dyn_rows if r["density"] == d and r["algorithm"] == algo]
            caps = [r for r in sub if r["outcome"] == "captured"]
            escs = [r for r in sub if r["outcome"] == "escaped"]
            touts = [r for r in sub if r["outcome"] == "timeout"]
            cap_t = statistics.mean(r["ticks"] for r in caps) if caps else 0.0
            all_t = statistics.mean(r["ticks"] for r in sub)
            avg_exp = statistics.mean(r["total_expanded"] for r in sub)
            print(
                f"  {int(d*100)}% {algo:5s} | Cap:{len(caps):2d}/30 ({len(caps)/30*100:5.1f}%) | "
                f"Esc:{len(escs):2d}/30 ({len(escs)/30*100:5.1f}%) | Tout:{len(touts):2d}/30 ({len(touts)/30*100:5.1f}%) | "
                f"CapTicks:{cap_t:5.1f} | AllTicks:{all_t:5.1f} | Exp:{avg_exp:6.0f}",
                flush=True,
            )

    # 3. 720-Run Adversarial Suite (Scripted vs Evasive | Direct vs Hybrid | Cell-Swap caught)
    print("\n=== [3/4] Running 720 Adversarial Experiments (Scripted & Evasive) ===", flush=True)
    adv_rows = []
    for d in DENSITIES:
        print(f"  Density {int(d*100)}%...", flush=True)
        for ep in range(ADV_EPISODES):
            map_seed = 1000 + int(d * 100) * 100 + ep
            grid = generate_map(40, d, seed=map_seed)
            for p_mode in ("scripted", "evasive"):
                for policy in ("direct", "hybrid"):
                    for algo in ("astar", "bfs"):
                        outcome, ticks, replans, expanded = run_adversarial_episode(
                            grid,
                            algorithm=algo,
                            policy=policy,
                            player_mode=p_mode,
                            seed=ep,
                        )
                        adv_rows.append({
                            "density": d,
                            "episode": ep,
                            "map_seed": map_seed,
                            "player_mode": p_mode,
                            "policy": policy,
                            "algorithm": algo,
                            "outcome": outcome,
                            "ticks": ticks,
                            "replans": replans,
                            "total_expanded": expanded,
                        })
    write_csv("results/adversarial_720_results.csv", adv_rows)
    for d in DENSITIES:
        for p_mode in ("scripted", "evasive"):
            for policy in ("direct", "hybrid"):
                for algo in ("astar", "bfs"):
                    sub = [
                        r for r in adv_rows
                        if r["density"] == d
                        and r["player_mode"] == p_mode
                        and r["policy"] == policy
                        and r["algorithm"] == algo
                    ]
                    caps = [r for r in sub if r["outcome"] == "captured"]
                    escs = [r for r in sub if r["outcome"] == "escaped"]
                    touts = [r for r in sub if r["outcome"] == "timeout"]
                    cap_t = statistics.mean(r["ticks"] for r in caps) if caps else 0.0
                    all_t = statistics.mean(r["ticks"] for r in sub)
                    avg_exp = statistics.mean(r["total_expanded"] for r in sub)
                    print(
                        f"  {int(d*100)}% | {p_mode:8s} | {policy:6s} | {algo:5s} | "
                        f"Cap:{len(caps):2d}/30 ({len(caps)/30*100:5.1f}%) | "
                        f"Esc:{len(escs):2d}/30 ({len(escs)/30*100:5.1f}%) | "
                        f"Tout:{len(touts):2d}/30 ({len(touts)/30*100:5.1f}%) | "
                        f"CapTicks:{cap_t:5.1f} | AllTicks:{all_t:5.1f} | Exp:{avg_exp:6.0f}",
                        flush=True,
                    )

    # 4. Generate All 5 Final Plots
    print("\n=== [4/4] Generating All 5 Final Plots in results/plots/ ===", flush=True)
    generate_all_five_plots()
    elapsed = time.perf_counter() - t_start
    print(f"All 4 CSV datasets and 5 plots generated successfully in {elapsed:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
