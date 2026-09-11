"""Grid pathfinding utilities (breadth-first search).

Shared by the environment (solvability guarantee, optimal-path metrics, and the
expert oracle), the evaluation baselines, and the tests.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable

# 4-connected moves, index-aligned with the environment's action encoding:
# 0=up, 1=right, 2=down, 3=left.
MOVES: tuple[tuple[int, int], ...] = ((-1, 0), (0, 1), (1, 0), (0, -1))

Cell = tuple[int, int]


def shortest_path(
    size: int,
    obstacles: Iterable[Cell],
    start: Cell,
    goal: Cell,
) -> list[Cell] | None:
    """Return the shortest cell path from ``start`` to ``goal`` (inclusive).

    Returns ``None`` when no obstacle-free path exists.
    """
    start, goal = (int(start[0]), int(start[1])), (int(goal[0]), int(goal[1]))
    blocked = {(int(o[0]), int(o[1])) for o in obstacles}
    if start in blocked or goal in blocked:
        return None
    if start == goal:
        return [start]

    prev: dict[Cell, Cell | None] = {start: None}
    queue: deque[Cell] = deque([start])
    while queue:
        current = queue.popleft()
        for dr, dc in MOVES:
            nxt = (current[0] + dr, current[1] + dc)
            if not (0 <= nxt[0] < size and 0 <= nxt[1] < size):
                continue
            if nxt in blocked or nxt in prev:
                continue
            prev[nxt] = current
            if nxt == goal:
                return _reconstruct(prev, goal)
            queue.append(nxt)
    return None


def _reconstruct(prev: dict[Cell, Cell | None], goal: Cell) -> list[Cell]:
    path: list[Cell] = [goal]
    node = prev[goal]
    while node is not None:
        path.append(node)
        node = prev[node]
    path.reverse()
    return path


def shortest_path_length(
    size: int,
    obstacles: Iterable[Cell],
    start: Cell,
    goal: Cell,
) -> int | None:
    """Number of steps on the shortest path, or ``None`` if unreachable."""
    path = shortest_path(size, obstacles, start, goal)
    return None if path is None else len(path) - 1


def next_optimal_action(
    size: int,
    obstacles: Iterable[Cell],
    start: Cell,
    goal: Cell,
) -> int | None:
    """Action index that advances one step along the shortest path.

    Returns ``None`` when already at the goal or no path exists.
    """
    path = shortest_path(size, obstacles, start, goal)
    if path is None or len(path) < 2:
        return None
    delta = (path[1][0] - path[0][0], path[1][1] - path[0][1])
    return MOVES.index(delta)
