"""Hand-written answer for BoxLift: heaviest box first, with the lifters still free in the step."""
DATA = {"boxes": [], "lifters": []}  # replaced by scripted_llm.py


def solve(boxes, lifters):
    left = sorted(boxes, reverse=True)
    steps = []
    while left:
        free = list(range(len(lifters)))
        step = []
        for box in list(left):
            team = []
            for index in free:
                team.append(index)
                if sum(lifters[i] for i in team) >= box:
                    step.append((box, team))
                    left.remove(box)
                    free = [i for i in free if i not in team]
                    break
        steps.append(step)
    return steps


plan = solve(DATA["boxes"], DATA["lifters"])
print("<<<" + "\n".join(f"Step {n}: {step}" for n, step in enumerate(plan, 1)) + ">>>")
