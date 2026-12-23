"""Scripted stand-in for the OpenAI chat API. No language model is involved.

It recognises which agent of Code-as-Symbolic-Planner is asking (TaskLLM, SteerLLM, CheckLLM or the
answer extractor) and returns a hand-written answer. Two modes:

  search   TaskLLM first hard-codes a wrong plan, SteerLLM asks for a search, TaskLLM returns one of
           the programs in docker/solvers with the data of the question, SteerLLM returns the answer.
  trivial  SteerLLM accepts the hard-coded wrong plan at once (negative control).
"""
import ast
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

SOLVERS = Path(__file__).resolve().parent / "solvers"


def json_after(label, text):
    return json.JSONDecoder().raw_decode(text.split(label, 1)[1].lstrip())[0]


def list_after(label, text):
    return ast.literal_eval(text.split(label, 1)[1].split("\n", 1)[0].strip())


def parse(question):
    """Return (task, data, wrong plan) for a question written by the upstream prompt functions."""
    if "Blocksworld Task:" in question:
        states = []
        for label in ("Initial State:\n", "Goal State:\n"):
            block = question.split(label, 1)[1].split("\n\n", 1)[0]
            states.append({k: v.split() for k, v in re.findall(r"^(stack\d+): ?(.*)$", block, re.M)})
        names = list(states[0])
        source = next(n for n in names if states[0][n])
        other = next(n for n in names if n != source)
        return ("blocksworld", {"initial": states[0], "goal": states[1]},
                f"Move {states[0][source][-1]} from {source} to {other}")
    if "Task: BoxLift" in question:
        boxes = list_after("following weights:", question)
        lifters = list_after("maximum lifting capacities:", question)
        return ("boxlift", {"boxes": boxes, "lifters": lifters},
                f"Step 1: [({max(boxes)}, {list(range(len(lifters)))})]")
    if "Gridworld planning problem" in question:
        data = {"adjacency": json_after("Adjacency:", question), "obstacles": list_after("Obstacles:", question),
                "goals": list_after("Goals:", question),
                "initial": re.search(r"Initial robot position: (\S+)", question).group(1)}
        return "gridworld", data, json.dumps([data["initial"]] + data["goals"])
    if "There is one robot arm in each cell" in question:
        data = {"adjacency": json_after("Adjacency:", question), "initial": json_after("Initial state:", question),
                "goal": json_after("Goal locations:", question)}
        outside = dict.fromkeys(data["initial"], "C0,0")
        return "boxnet_v2", data, json.dumps([data["initial"], outside, data["goal"]])
    cells = [[float(x), float(y), ast.literal_eval(items)] for x, y, items in
             re.findall(r"I am in square\[([\d.]+), ([\d.]+)\], I can observe (\[.*?\]),", question)]
    return "boxnet1", {"cells": cells}, json.dumps([{"Agent[0.5, 0.5]": "move(box_none, square[0.5, 1.5])"}])


def reply(messages, mode):
    users = [m["content"] for m in messages if m["role"] == "user"]
    last = users[-1]
    if last.lstrip().startswith("Given the following question and the answer from other LLMs"):
        return "```python\nprint('The scripted checker does not check the answer.')\n```"
    if "The final returned guidance prompt should be of the format" in last:
        if mode == "trivial" or len(users) > 2:
            return "<<<Return Answer>>>"
        return "<<<The code only displays an answer. Write a search algorithm that computes it.>>>"
    if last.startswith("Your task is to extract the final answer"):
        return "<<<No answer found>>>"
    task, data, wrong = parse(users[0])
    if len(users) == 1:
        code = f'print("<" * 3 + {wrong!r} + ">" * 3)'
    else:
        source = (SOLVERS / f"{task}.py").read_text()
        code = re.sub(r"^DATA = .*$", lambda _: f"DATA = {data!r}", source, count=1, flags=re.M)
    return f"```python\n{code.rstrip()}\n```"


def serve(mode):
    """Start the server on a free local port and return its base URL."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            message = {"role": "assistant", "content": reply(request["messages"], mode)}
            body = json.dumps({"id": "scripted", "object": "chat.completion", "created": 0, "model": "scripted",
                               "choices": [{"index": 0, "finish_reason": "stop", "message": message}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            """Keep the demo output short."""

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{server.server_port}/v1"
