"""Chase simulation on a 100 ms logical clock.

Player moves every 3rd tick, ghosts every 4th tick. Any change of the player's
cell triggers replanning for all ghosts. Capture is checked before exit.
"""
import random
from dataclasses import dataclass
from typing import List

from .agents import GhostAgent
from .grid import open_cells
from .search import ALGORITHMS

TICK_MS = 100
PLAYER_EVERY = 3
GHOST_EVERY = 4


def caught(player_prev, player_now, ghost_prev, ghost_now) -> bool:
    """True if the ghost occupies the player's cell, or if they swapped cells this tick
    (player and ghost both moved and crossed each other)."""
    if ghost_now == player_now:
        return True
    return ghost_now == player_prev and ghost_prev == player_now


@dataclass
class ChaseResult:
    outcome: str          # "captured", "escaped" or "timeout"
    ticks: int
    replans: int
    total_expanded: int


def run_chase(grid, algorithm="astar", n_ghosts=5, seed=None, max_ticks=2000) -> ChaseResult:
    """Scripted chase: the player walks the shortest route to a random exit cell."""
    rng = random.Random(seed)
    cells = open_cells(grid)
    rng.shuffle(cells)
    player = cells.pop()
    exit_cell = cells.pop()
    ghosts: List[GhostAgent] = [GhostAgent(cells.pop(), algorithm) for _ in range(n_ghosts)]

    player_path = ALGORITHMS["bfs"](grid, player, exit_cell).path
    idx = 0
    replans = 0
    expanded = 0

    for g in ghosts:                       # initial plan
        g.plan(grid, player)
        expanded += g.last_expanded
    replans += 1

    for tick in range(1, max_ticks + 1):
        moved = False
        player_prev = player
        ghost_prev = [g.pos for g in ghosts]
        if tick % PLAYER_EVERY == 0 and idx < len(player_path) - 1:
            idx += 1
            player = player_path[idx]
            moved = True
        if tick % GHOST_EVERY == 0:
            for g in ghosts:
                g.step()
        if moved:                          # player cell changed -> replan all ghosts
            for g in ghosts:
                g.plan(grid, player)
                expanded += g.last_expanded
            replans += 1
        if any(caught(player_prev, player, gp, g.pos)      # capture (incl. swap) has priority
               for g, gp in zip(ghosts, ghost_prev)):
            return ChaseResult("captured", tick, replans, expanded)
        if player == exit_cell:
            return ChaseResult("escaped", tick, replans, expanded)
    return ChaseResult("timeout", max_ticks, replans, expanded)
