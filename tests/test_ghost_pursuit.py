import random
import unittest

from ghost_pursuit.grid import generate_map, is_connected, open_cells, manhattan, neighbors
from ghost_pursuit.search import astar, bfs
from ghost_pursuit.agents import GhostAgent
from ghost_pursuit.simulation import run_chase, caught

DENSITIES = [0.10, 0.20, 0.30]


class TestGrid(unittest.TestCase):
    def test_map_connected_with_right_density(self):
        for d in DENSITIES:
            with self.subTest(density=d):
                g = generate_map(40, d, seed=3)
                self.assertEqual((len(g), len(g[0])), (40, 40))
                self.assertTrue(is_connected(g))
                self.assertEqual(sum(map(sum, g)), round(1600 * d))


class TestSearch(unittest.TestCase):
    def assert_valid_path(self, grid, path, start, goal):
        self.assertEqual((path[0], path[-1]), (start, goal))
        for a, b in zip(path, path[1:]):
            self.assertIn(b, set(neighbors(grid, a)))  # legal move, no walls

    def test_astar_matches_bfs_shortest_length(self):
        rng = random.Random(0)
        for d in DENSITIES:
            for m in range(10):
                g = generate_map(40, d, seed=m)
                cells = open_cells(g)
                for _ in range(5):
                    s, t = rng.sample(cells, 2)
                    a, b = astar(g, s, t), bfs(g, s, t)
                    self.assertEqual(a.length, b.length)
                    self.assert_valid_path(g, a.path, s, t)
                    self.assert_valid_path(g, b.path, s, t)

    def test_start_equals_goal(self):
        g = generate_map(10, 0.1, seed=1)
        s = open_cells(g)[0]
        self.assertEqual(astar(g, s, s).length, 0)
        self.assertEqual(bfs(g, s, s).length, 0)

    def test_unreachable_goal(self):
        g = [[0, 1, 0], [0, 1, 0], [0, 1, 0]]
        self.assertIsNone(astar(g, (0, 0), (0, 2)).path)
        self.assertIsNone(bfs(g, (0, 0), (0, 2)).path)

    def test_wall_endpoint(self):
        g = [[0, 1], [0, 0]]
        self.assertIsNone(astar(g, (0, 0), (0, 1)).path)

    def test_manhattan_exact_on_open_grid(self):
        g = [[0] * 10 for _ in range(10)]
        self.assertEqual(astar(g, (0, 0), (9, 9)).length, manhattan((0, 0), (9, 9)))


class TestAgentAndSimulation(unittest.TestCase):
    def test_ghost_follows_cached_path(self):
        g = [[0] * 5 for _ in range(5)]
        ghost = GhostAgent((0, 0), "astar")
        ghost.plan(g, (0, 3))
        self.assertEqual([ghost.step() for _ in range(3)], [(0, 1), (0, 2), (0, 3)])
        self.assertEqual(ghost.step(), (0, 3))

    def test_caught_same_cell(self):
        self.assertTrue(caught((0, 0), (0, 1), (0, 2), (0, 1)))

    def test_caught_when_swapping_cells(self):
        # player (0,0)->(0,1) while ghost (0,1)->(0,0): they cross, so it is a capture
        self.assertTrue(caught((0, 0), (0, 1), (0, 1), (0, 0)))

    def test_not_caught_when_apart(self):
        self.assertFalse(caught((0, 0), (0, 1), (3, 3), (3, 2)))
        # ghost stays still on the player's previous cell (player just left): no swap
        self.assertFalse(caught((0, 0), (0, 1), (0, 0), (0, 0)))

    def test_chase_deterministic(self):
        g = generate_map(40, 0.2, seed=5)
        self.assertEqual(run_chase(g, "astar", seed=9), run_chase(g, "astar", seed=9))

    def test_both_algorithms_same_outcome_astar_less_work(self):
        g = generate_map(40, 0.2, seed=5)
        a, b = run_chase(g, "astar", seed=9), run_chase(g, "bfs", seed=9)
        self.assertEqual((a.outcome, a.replans), (b.outcome, b.replans))
        self.assertLess(a.total_expanded, b.total_expanded)


if __name__ == "__main__":
    unittest.main()
