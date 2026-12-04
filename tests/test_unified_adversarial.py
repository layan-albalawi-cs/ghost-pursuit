"""AI-assisted regression tests; team review required before academic submission."""
import csv
import random
import unittest
from pathlib import Path
from unittest.mock import patch

from ghost_pursuit.agents import GhostAgent
from ghost_pursuit.grid import generate_map, neighbors
from ghost_pursuit.simulation import caught, run_chase
from ghost_pursuit.run_all_unified import caught as adversarial_caught, evasive_step, run_adversarial_episode

ROOT = Path(__file__).resolve().parents[1]


class TestUnifiedAdversarial(unittest.TestCase):
    def test_capture_rule_matches_core(self):
        cases = [((0,0),(0,1),(0,2),(0,1)), ((0,0),(0,1),(0,1),(0,0)),
                 ((0,0),(0,1),(0,0),(0,0)), ((0,0),(0,1),(2,2),(2,1))]
        for args in cases:
            self.assertEqual(adversarial_caught(*args), caught(*args))

    def test_evasion_moves_legally_and_is_seeded(self):
        grid = [[0]*7 for _ in range(7)]
        grid[2][3] = 1
        ghosts = [GhostAgent((3,2), 'astar')]
        args = (grid, (3,3), (3,6), ghosts)
        first = evasive_step(*args, random.Random(8))
        self.assertIn(first, list(neighbors(grid, (3,3))))
        self.assertEqual(first, evasive_step(*args, random.Random(8)))
        self.assertNotEqual(first, ghosts[0].pos)

    def test_direct_scripted_matches_baseline(self):
        grid = generate_map(10, 0.2, seed=10)
        for alg in ('astar', 'bfs'):
            baseline = run_chase(grid, alg, seed=8, max_ticks=100)
            actual = run_adversarial_episode(grid, alg, 'direct', 'scripted', seed=8, max_ticks=100)
            self.assertEqual(actual, (baseline.outcome, baseline.ticks, baseline.replans, baseline.total_expanded))

    def test_hybrid_and_evasive_are_deterministic(self):
        grid = generate_map(10, 0.2, seed=12)
        for alg in ('astar', 'bfs'):
            for player in ('scripted', 'evasive'):
                args = (grid, alg, 'hybrid', player)
                result = run_adversarial_episode(*args, seed=9, max_ticks=60)
                self.assertEqual(result, run_adversarial_episode(*args, seed=9, max_ticks=60))
                self.assertIn(result[0], ('captured', 'escaped', 'timeout'))
                self.assertLessEqual(result[1], 60)

    def test_capture_has_priority_in_adversarial_runner(self):
        grid = [[0]*5 for _ in range(5)]
        with patch('ghost_pursuit.run_all_unified.caught', return_value=True) as mock:
            result = run_adversarial_episode(grid, seed=3, max_ticks=5)
        self.assertTrue(mock.called)
        self.assertEqual(result[:2], ('captured', 1))

    def test_committed_adversarial_sample(self):
        with (ROOT/'results/adversarial_720_results.csv').open(newline='') as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 720)
        selected = [r for r in rows if int(r['episode']) == 0]
        self.assertEqual(len(selected), 24)
        grids = {}
        for r in selected:
            seed = int(r['map_seed'])
            if seed not in grids:
                grids[seed] = generate_map(40, float(r['density']), seed=seed)
            result = run_adversarial_episode(grids[seed], r['algorithm'], r['policy'], r['player_mode'], seed=0)
            self.assertEqual(result, (r['outcome'], int(r['ticks']), int(r['replans']), int(r['total_expanded'])))
