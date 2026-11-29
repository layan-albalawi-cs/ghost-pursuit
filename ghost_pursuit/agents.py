"""Goal-based ghost agent: state = grid position, actions = U/D/L/R, goal = player cell."""
from typing import List, Optional

from .search import ALGORITHMS, Pos


class GhostAgent:
    def __init__(self, pos: Pos, algorithm: str = "astar"):
        self.pos = pos
        self.algorithm = ALGORITHMS[algorithm]
        self.path: List[Pos] = []   # cached route; path[0] is the current cell
        self.last_expanded = 0

    def plan(self, grid, goal: Pos):
        """Replan toward the player's current cell and cache the route."""
        result = self.algorithm(grid, self.pos, goal)
        self.last_expanded = result.expanded
        self.path = result.path or [self.pos]
        return result

    def step(self) -> Pos:
        """Advance one cell along the cached path (stay put if there is none)."""
        if len(self.path) > 1:
            self.path.pop(0)
            self.pos = self.path[0]
        return self.pos
