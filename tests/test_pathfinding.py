"""Tests for the BFS pathfinding utilities."""

from __future__ import annotations

from rl_env.envs.pathfinding import (
    next_optimal_action,
    shortest_path,
    shortest_path_length,
)


def test_shortest_path_empty_grid() -> None:
    # Manhattan distance on a clear grid.
    assert shortest_path_length(5, [], (0, 0), (4, 4)) == 8


def test_shortest_path_same_cell() -> None:
    assert shortest_path(3, [], (1, 1), (1, 1)) == [(1, 1)]
    assert shortest_path_length(3, [], (1, 1), (1, 1)) == 0


def test_shortest_path_routes_around_obstacles() -> None:
    # A wall across row 1 with a single gap forces a detour.
    obstacles = [(1, 0), (1, 1), (1, 2)]
    length = shortest_path_length(4, obstacles, (0, 0), (3, 0))
    assert length is not None and length > 3


def test_unreachable_returns_none() -> None:
    # A detour exists when only the direct route is blocked.
    detour = [(0, 1), (1, 1)]
    assert shortest_path_length(3, detour, (0, 0), (2, 2)) == 4
    # Walling off the goal's only neighbours makes it unreachable.
    walled = [(2, 1), (1, 2)]
    assert shortest_path_length(3, walled, (0, 0), (2, 2)) is None


def test_next_action_points_along_path() -> None:
    # From (0,0) to (0,2) the first optimal move is right (action 1).
    assert next_optimal_action(3, [], (0, 0), (0, 2)) == 1
    # From (0,0) to (2,0) the first optimal move is down (action 2).
    assert next_optimal_action(3, [], (0, 0), (2, 0)) == 2


def test_next_action_at_goal_is_none() -> None:
    assert next_optimal_action(3, [], (2, 2), (2, 2)) is None


def test_blocked_start_or_goal_returns_none() -> None:
    assert shortest_path(3, [(0, 0)], (0, 0), (2, 2)) is None
    assert shortest_path(3, [(2, 2)], (0, 0), (2, 2)) is None
