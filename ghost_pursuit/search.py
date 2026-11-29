"""A* (Manhattan heuristic) and FIFO BFS on a 4-connected unit-cost grid."""
import heapq
from collections import deque
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from .grid import manhattan, neighbors

Pos = Tuple[int, int]


@dataclass
class SearchResult:
    path: Optional[List[Pos]]          # start..goal inclusive, or None if unreachable
    expanded: int = 0                  # unique states expanded (removed from the frontier and processed)

    @property
    def length(self):
        """Path cost in steps (None if no path)."""
        return None if self.path is None else len(self.path) - 1


def _reconstruct(parent, goal):
    path = [goal]
    while parent[path[-1]] is not None:
        path.append(parent[path[-1]])
    path.reverse()
    return path


def astar(grid, start: Pos, goal: Pos) -> SearchResult:
    if grid[start[0]][start[1]] or grid[goal[0]][goal[1]]:
        return SearchResult(None, 0)
    counter = 0  # tie-breaker so the heap never compares positions
    frontier = [(manhattan(start, goal), 0, counter, start)]
    g_cost = {start: 0}
    parent = {start: None}
    closed = set()
    expanded = 0
    while frontier:
        _, g, _, cur = heapq.heappop(frontier)
        if cur in closed:
            continue  # stale heap entry
        closed.add(cur)
        expanded += 1
        if cur == goal:
            return SearchResult(_reconstruct(parent, goal), expanded)
        for nb in neighbors(grid, cur):
            ng = g + 1
            if nb not in g_cost or ng < g_cost[nb]:
                g_cost[nb] = ng
                parent[nb] = cur
                counter += 1
                heapq.heappush(frontier, (ng + manhattan(nb, goal), ng, counter, nb))
    return SearchResult(None, expanded)


def bfs(grid, start: Pos, goal: Pos) -> SearchResult:
    if grid[start[0]][start[1]] or grid[goal[0]][goal[1]]:
        return SearchResult(None, 0)
    queue = deque([start])
    parent = {start: None}
    expanded = 0
    while queue:
        cur = queue.popleft()
        expanded += 1
        if cur == goal:
            return SearchResult(_reconstruct(parent, goal), expanded)
        for nb in neighbors(grid, cur):
            if nb not in parent:
                parent[nb] = cur
                queue.append(nb)
    return SearchResult(None, expanded)


ALGORITHMS = {"astar": astar, "bfs": bfs}
