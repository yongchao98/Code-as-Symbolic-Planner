"""Hand-written answer for Blocksworld: weighted A* over stack configurations."""
import heapq

DATA = {"initial": {}, "goal": {}}  # replaced by scripted_llm.py


def misplaced(state, goal):
    """Count the blocks that are not yet on a correct pile."""
    total = 0
    for stack, want in zip(state, goal):
        good = 0
        while good < min(len(stack), len(want)) and stack[good] == want[good]:
            good += 1
        total += len(stack) - good
    return total


def solve(initial, goal):
    names = list(initial)
    start = tuple(tuple(initial[n]) for n in names)
    target = tuple(tuple(goal.get(n, ())) for n in names)
    queue = [(0, 0, 0, start, None)]
    seen = {start}
    count = 0
    while queue:
        _, _, depth, state, path = heapq.heappop(queue)
        if state == target:
            moves = []
            while path:
                move, path = path
                moves.append(move)
            return moves[::-1]
        for i, source in enumerate(state):
            for j in range(len(state)):
                if not source or i == j:
                    continue
                new = list(state)
                new[i] = source[:-1]
                new[j] = state[j] + (source[-1],)
                new = tuple(new)
                if new in seen:
                    continue
                seen.add(new)
                count += 1
                move = f"Move {source[-1]} from {names[i]} to {names[j]}"
                cost = depth + 1 + 3 * misplaced(new, target)
                heapq.heappush(queue, (cost, count, depth + 1, new, (move, path)))
    return []


print("<<<" + "\n".join(solve(DATA["initial"], DATA["goal"])) + ">>>")
