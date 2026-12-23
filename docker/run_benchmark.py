"""Run the unchanged upstream benchmark loops of Code-as-Symbolic-Planner without a paid API.

  python docker/run_benchmark.py                    scripted answers: self-test of the framework, PASS/FAIL
  python docker/run_benchmark.py --llm URL          a local OpenAI-compatible server answers instead
      --iterations N    first N iterations of every configuration (default: all of the upstream loop)
      --rounds N        maximum guidance rounds (default: as Code-as-Symbolic-Planner.py; 0 = "Code Answer")
      --tasks a,b       subset of the tasks

Results go to $DEMO_OUT, or to a temporary directory.
"""
import argparse
import builtins
import contextlib
import hashlib
import json
import multiprocessing
import os
import resource
import subprocess
import sys
import tempfile
import time
import traceback
from importlib import import_module
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "docker")]

# task: module, function, dataset, guidance rounds of the upstream main script, iterations, samples
TASKS = {
    "blocksworld": ("run_Blocksworld_RoboSteer_test", "run_blocksworld", "Blocksworld_dataset", 2, 5, 70),
    "boxlift": ("run_BoxLift_RoboSteer_test", "run_boxlift", "BoxLift_dataset", 2, 5, 70),
    "boxnet_v2": ("run_Boxnet_v2_RoboSteer_test", "run_boxnet1_v2", "BoxNet1_v2_dataset", 2, 10, 70),
    "gridworld": ("run_Gridworld_RoboSteer_test", "run_gridworld", "GridWorld1_dataset", 3, 5, 35),
    "boxnet1": ("run_BoxNet1_RoboSteer_test", "run_boxnet1", "BoxNet1_dataset", 2, 20, 140),
}


def patch_timeouts():
    """Upstream adds text to TimeoutExpired.stderr, which is bytes when a program wrote to stderr."""
    original = subprocess.run

    def run(*args, **kwargs):
        try:
            return original(*args, **kwargs)
        except subprocess.TimeoutExpired as error:
            if isinstance(error.stderr, bytes):
                error.stderr = error.stderr.decode(errors="replace")
            raise

    subprocess.run = run


def patch_requests(models, url, out, max_tokens):
    """Log and store every request; end the loop of a sample when its prompt exceeds the context."""
    from openai import BadRequestError

    os.environ["OPENAI_BASE_URL"] = url
    models.openai_api_key = "not-needed"
    models.GPT_response.__defaults__ = (max_tokens, 0.0)
    original = models.GPT_response_once
    cache = out
    cache.mkdir(parents=True, exist_ok=True)

    def once(system, question, model, interpreter, users, answers, **options):
        key = hashlib.sha256(json.dumps([users, answers]).encode()).hexdigest()[:24]
        stored = cache / f"{key}.json"
        if stored.exists():
            return json.loads(stored.read_text())["answer"]
        start = time.time()
        try:
            answer = original(system, question, model, interpreter, users, answers, **options)
        except BadRequestError as error:
            if "context" not in str(error):
                raise
            print("[demo] prompt longer than the context of the local model: loop ended")
            answer = "<<<Terminate>>>"
        stored.write_text(json.dumps({"prompt": users[-1], "answer": answer, "seconds": time.time() - start}))
        return answer

    models.GPT_response_once = once


def patch_iterations(module, function, upstream, wanted):
    """Shorten only the hard-coded `range(<upstream>)` loop inside the upstream run function."""

    def limited(*args):
        caller = sys._getframe(1).f_code.co_name
        return builtins.range(wanted) if caller == function and args == (upstream,) else builtins.range(*args)

    module.range = limited


def run_task(job):
    task, options, url, out = job
    name, function, dataset, rounds, iterations, _ = TASKS[task]
    rounds = rounds if options.rounds is None else options.rounds
    resource.setrlimit(resource.RLIMIT_AS, (options.memory << 30, options.memory << 30))
    out.mkdir(parents=True, exist_ok=True)
    os.chdir(ROOT)
    patch_timeouts()
    patch_requests(import_module("generation_models"), url, out.parent / "requests", options.max_tokens)
    module = import_module(f"benchmark.{name}")
    if options.iterations and options.iterations < iterations:
        patch_iterations(module, function, iterations, options.iterations)
    start = time.time()
    error = ""
    with open(out / f"{task}.log", "w", buffering=1) as log, contextlib.redirect_stdout(log):
        try:
            getattr(module, function)(f"dataset_gather/{dataset}", str(out / task), str(out), "gpt-4o",
                                      rounds, "", "gpt-4o")
        except Exception as problem:
            traceback.print_exc(file=log)
            error = f"{type(problem).__name__}: {problem}"
    lines = [x for x in (out / f"{task}.log").read_text().splitlines() if x.startswith("Correct/all:")]
    correct, total = map(int, lines[-1].split(":")[1].split("/")) if lines else (0, 0)
    folders = len(list((out / task).glob("*/*/conversation_data.json")))
    return {"task": task, "correct": correct, "total": total, "result_folders": folders,
            "seconds": round(time.time() - start, 1), "error": error}


def run_all(label, options, url, out):
    jobs = [(task, options, url, out / label) for task in options.tasks.split(",")]
    results = []
    with multiprocessing.get_context("spawn").Pool(options.workers, maxtasksperchild=1) as pool:
        for r in pool.imap(run_task, jobs, chunksize=1):
            print(f"[demo] {label:8} {r['task']:12} correct {r['correct']:3}/{r['total']:<3} "
                  f"result folders {r['result_folders']:3}  {r['seconds']:7.1f} s  {r['error']}", flush=True)
            results.append(r)
    (out / label / "summary.json").write_text(json.dumps(results, indent=1))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--llm", default="")
    parser.add_argument("--label", default="llm")
    parser.add_argument("--tasks", default=",".join(TASKS))
    parser.add_argument("--iterations", type=int)
    parser.add_argument("--rounds", type=int)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--memory", type=int, default=3, help="GiB of address space per program")
    options = parser.parse_args()
    out = Path(os.environ.get("DEMO_OUT") or tempfile.mkdtemp(prefix="demo_"))
    if options.llm:
        run_all(options.label, options, options.llm, out)
        return 0

    from scripted_llm import serve

    print("[demo] No language model: scripted, hand-written answers. This tests the framework, not the method.")
    good = run_all("search", options, serve("search"), out / "search_run")
    bad = run_all("trivial", options, serve("trivial"), out / "trivial_run")
    full = options.iterations is None
    ok = all(r["correct"] == r["total"] > 0 and not r["error"] and (not full or r["total"] == TASKS[r["task"]][5])
             for r in good)
    rejected = all(r["correct"] == 0 < r["total"] and not r["error"] for r in bad)
    print(f"[demo] RESULT: {'PASS' if ok and rejected else 'FAIL'} (framework self-test: search programs "
          f"{sum(r['correct'] for r in good)}/{sum(r['total'] for r in good)} correct, wrong plans "
          f"{sum(r['correct'] for r in bad)}/{sum(r['total'] for r in bad)} accepted)")
    return 0 if ok and rejected else 1


if __name__ == "__main__":
    sys.exit(main())
