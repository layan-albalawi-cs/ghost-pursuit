"""Map generator and grid helpers. 0 = walkable, 1 = wall. Cells are (row, col)."""
import random
from collections import deque

DIRS = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # up, down, left, right


def neighbors(grid, pos):
    """Walkable 4-neighbours of pos (unit cost each)."""
    r, c = pos
    n = len(grid)
    for dr, dc in DIRS:
        nr, nc = r + dr, c + dc
        if 0 <= nr < n and 0 <= nc < n and grid[nr][nc] == 0:
            yield (nr, nc)


def open_cells(grid):
    return [(r, c) for r, row in enumerate(grid) for c, v in enumerate(row) if v == 0]


def is_connected(grid):
    """True if all walkable cells form a single connected region."""
    cells = open_cells(grid)
    if not cells:
        return False
    seen = {cells[0]}
    queue = deque([cells[0]])
    while queue:
        cur = queue.popleft()
        for nb in neighbors(grid, cur):
            if nb not in seen:
                seen.add(nb)
                queue.append(nb)
    return len(seen) == len(cells)


def generate_map(size=40, density=0.2, seed=None):
    """Random size x size grid with `density` fraction of walls, always connected.

    Walls are added one at a time in random order; a wall is skipped if it would
    disconnect the walkable area. This guarantees connectivity even at 30% walls,
    where plain random placement almost always leaves isolated cells.
    """
    rng = random.Random(seed)
    target = int(round(size * size * density))
    grid = [[0] * size for _ in range(size)]
    order = [(r, c) for r in range(size) for c in range(size)]
    rng.shuffle(order)
    walls = 0
    for r, c in order:
        if walls >= target:
            break
        grid[r][c] = 1
        if is_connected(grid):
            walls += 1
        else:
            grid[r][c] = 0
    if walls < target:
        raise RuntimeError("could not reach requested density while staying connected")
    return grid


def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])
