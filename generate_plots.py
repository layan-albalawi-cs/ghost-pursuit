import os
import pandas as pd
import matplotlib.pyplot as plt

os.makedirs("results/plots", exist_ok=True)
static_df = pd.read_csv("results/static_results.csv")
latency_df = pd.read_csv("results/latency_results.csv")

densities = [0.10, 0.20, 0.30]
labels = ["10% Obstacles", "20% Obstacles", "30% Obstacles"]
x = range(len(labels))
width = 0.35

# 1. رسم Node Expansions
astar_exp = [static_df[static_df["density"] == d]["astar_expanded"].mean() for d in densities]
bfs_exp = [static_df[static_df["density"] == d]["bfs_expanded"].mean() for d in densities]
plt.figure(figsize=(8, 5))
plt.bar([i - width/2 for i in x], astar_exp, width, label="A* (Manhattan)", color="#2ecc71")
plt.bar([i + width/2 for i in x], bfs_exp, width, label="BFS", color="#e74c3c")
plt.xticks(x, labels)
plt.ylabel("Average Node Expansions")
plt.title("Node Expansions: A* vs BFS Across Obstacle Densities")
plt.legend()
plt.grid(axis="y", linestyle="--", alpha=0.6)
plt.tight_layout()
plt.savefig("results/plots/node_expansions.png", dpi=300)
plt.close()

# 2. رسم p95 Latency
def calc_p95(series):
    # Explicitly use the linear-interpolation percentile convention.
    # This makes the calculation reproducible with pandas Series.quantile.
    return series.quantile(0.95, interpolation="linear")

astar_p95 = [calc_p95(latency_df[(latency_df["density"] == d) & (latency_df["algorithm"] == "astar")]["batch_ms"]) for d in densities]
bfs_p95 = [calc_p95(latency_df[(latency_df["density"] == d) & (latency_df["algorithm"] == "bfs")]["batch_ms"]) for d in densities]
plt.figure(figsize=(8, 5))
plt.plot(labels, astar_p95, marker="o", linewidth=2.5, label="A* (5-Ghost Batch)", color="#2ecc71")
plt.plot(labels, bfs_p95, marker="s", linewidth=2.5, label="BFS (5-Ghost Batch)", color="#e74c3c")
plt.ylabel("p95 Latency (ms)")
plt.title("5-Ghost Replanning p95 Latency vs Obstacle Density")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.6)
plt.tight_layout()
plt.savefig("results/plots/p95_latency.png", dpi=300)
plt.close()

# 3. رسم Execution Time
astar_time = [latency_df[(latency_df["density"] == d) & (latency_df["algorithm"] == "astar")]["batch_ms"].mean() for d in densities]
bfs_time = [latency_df[(latency_df["density"] == d) & (latency_df["algorithm"] == "bfs")]["batch_ms"].mean() for d in densities]
plt.figure(figsize=(8, 5))
plt.bar([i - width/2 for i in x], astar_time, width, label="A*", color="#3498db")
plt.bar([i + width/2 for i in x], bfs_time, width, label="BFS", color="#f39c12")
plt.xticks(x, labels)
plt.ylabel("Mean Execution Time (ms)")
plt.title("Mean Execution Time (5 Ghosts): A* vs BFS")
plt.legend()
plt.grid(axis="y", linestyle="--", alpha=0.6)
plt.tight_layout()
plt.savefig("results/plots/execution_time.png", dpi=300)
plt.close()

print("Saved 3 plots successfully in results/plots/")