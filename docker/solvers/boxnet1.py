"""Hand-written answer for BoxNet1: each box goes to the nearest free target of its colour."""
import json

DATA = {"cells": []}  # replaced by scripted_llm.py


def text(cell):
    return f"[{cell[0]}, {cell[1]}]"


boxes = []
targets = []
for x, y, items in DATA["cells"]:
    for item in items:
        kind, colour = item.split("_", 1)
        (boxes if kind == "box" else targets).append((colour, [x, y]))
plan = []
for colour, cell in boxes:
    same = [t for t in targets if t[0] == colour]
    best = min(same, key=lambda t: abs(t[1][0] - cell[0]) + abs(t[1][1] - cell[1]))
    targets.remove(best)
    here = list(cell)
    for axis in (0, 1):
        while here[axis] != best[1][axis]:
            nxt = list(here)
            nxt[axis] += 1 if best[1][axis] > here[axis] else -1
            plan.append({"Agent" + text(here): f"move(box_{colour}, square{text(nxt)})"})
            here = nxt
    plan.append({"Agent" + text(here): f"move(box_{colour}, target_{colour})"})
print("<<<" + json.dumps(plan) + ">>>")
