"""Hand-written answer for Gridworld: breadth-first search to the nearest goal, repeated."""
import json
from collections import deque

DATA = {"adjacency": {}, "obstacles": [], "goals": [], "initial": ""}  # replaced by scripted_llm.py


def path_to_nearest(adjacency, blocked, start, goals):
    parent = {start: None}
    queue = deque([start])
    while queue:
        cell = queue.popleft()
        if cell in goals:
            path = []
            while cell is not None:
                path.append(cell)
                cell = parent[cell]
            return path[::-1]
        for nxt in adjacency[cell]:
            if nxt not in parent and nxt not in blocked:
                parent[nxt] = cell
                queue.append(nxt)
    return [start]


plan = [DATA["initial"]] if DATA["initial"] else []
left = set(DATA["goals"])
while left:
    leg = path_to_nearest(DATA["adjacency"], set(DATA["obstacles"]), plan[-1], left)
    if leg[-1] not in left:
        break
    plan += leg[1:]
    left.discard(plan[-1])
print("<<<" + json.dumps(plan) + ">>>")
