"""Hand-written answer for BoxNet v2: one box at a time along a breadth-first shortest path."""
import json
from collections import deque

DATA = {"adjacency": {}, "initial": {}, "goal": {}}  # replaced by scripted_llm.py


def shortest_path(adjacency, start, end):
    parent = {start: None}
    queue = deque([start])
    while queue:
        cell = queue.popleft()
        if cell == end:
            break
        for nxt in adjacency[cell]:
            if nxt not in parent:
                parent[nxt] = cell
                queue.append(nxt)
    path = [end]
    while parent[path[-1]] is not None:
        path.append(parent[path[-1]])
    return path[::-1]


state = dict(DATA["initial"])
plan = [dict(state)]
for box, goal in DATA["goal"].items():
    for cell in shortest_path(DATA["adjacency"], state[box], goal)[1:]:
        state[box] = cell
        plan.append(dict(state))
print("<<<" + json.dumps(plan) + ">>>")
