---
venue: IROS
year: 2025
repo: yongchao98__Code-as-Symbolic-Planner
url: https://github.com/yongchao98/Code-as-Symbolic-Planner
commit: 185cfd0
paper: "Code-as-Symbolic-Planner: Foundation Model-Based Robot Planning via Symbolic Code Generation"
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/run_benchmark.py, docker/scripted_llm.py, docker/solvers/*.py, docker/run_llm.sh
base_image: python:3.11-slim-bookworm
gpu_required: "no (optional: Vulkan GPU for the local language model)"
data: "bundled (940 problem files); optional stand-in model Qwen2.5-Coder-7B-Instruct Q4_K_M (4.7 GB)"
demo: "Self-test of the framework: the unchanged benchmark loops and validators of five planning tasks, with scripted, hand-written answers in place of GPT-4o, and a negative control"
run_command: "docker build -t osrr/yongchao98__code-as-symbolic-planner:demo . && docker run --rm --network none osrr/yongchao98__code-as-symbolic-planner:demo"
result: partial
result_detail: "GPT-4o (paid) not used, so no success rate of the paper was reproduced. Framework self-test with hand-written programs: 385/385 accepted, 385/385 wrong plans rejected (same in 2 runs on each of two machines). With a local Qwen2.5-Coder-7B stand-in: Code Answer 1/42, full method 0/11 (31 of the 42 planned not run)"
fixes: "local server instead of api.openai.com; placeholder key; requirements resolved as of 2026-01-15; sympy, networkx and scipy added for generated programs; tokenizer cached; crash after a program timeout (bytes + str) avoided from outside; answers capped at 2048 tokens for the stand-in"
image_size: 557 MB
build_minutes: 10
work_minutes: 146
date: "2026-12-23"
---

## Summary

In Code-as-Symbolic-Planner one language model plays three agents. TaskLLM writes a program that computes the robot
plan, CheckLLM writes a program that checks it, and SteerLLM uses both results and a rule-based complexity score to ask
for a better program. The paper uses GPT-4o, Claude 3.5 Sonnet and Mistral Large, all paid. The repository has no
recorded answers.

The replication has two separate parts, and neither gives the paper's results:

- **A. Framework self-test, no language model.** The answers were **written by hand** for this replication. The
  upstream loops, program execution, answer extraction and validators run unchanged. They accept all 385 correct
  plans and reject all 385 wrong ones.
- **B. Stand-in model.** A free 7B model plays all agents. It solves 1 of 42 problems in one round (Code Answer) and
  0 of 11 with the full method. It is too weak to say anything about the paper's claim.

The result is **partial**. Reading and running the code also showed that the released loops present some problems more
than once (see the end of this log).

## Repository

- `Code-as-Symbolic-Planner.py` runs BoxNet v2, Blocksworld, BoxLift, BoxNet v2 again and Gridworld with GPT-4o.
- `benchmark/run_*_RoboSteer_test.py`: prompt, loop and validator of each task. `generation_models.py`: API clients
  and CheckLLM. `prompt.py`, `symbolic_code_check.py`: prompts and complexity checker. `dataset_gather/`: problems.
- Missing: the three motion-planning tasks (Path-Racecars, Shape Formation, Path-Drones), the PyBullet and real-robot
  experiments, SayCan and HMAS-2. `Test-Baseline-Methods.py` stops at its imports.
- MIT licence. No tests and no Docker files.

## Steps

1. **Paper.** arXiv 2503.01700v2. Target: Table I, Code-as-Symbolic-Planner against Code Answer, four discrete tasks.
2. **Criterion, written before the first run**. Part A passes if every sample is judged correct with
   the hand-written programs and none with the wrong plans. Part B is only reported.
3. **Image.** `requirements.txt` has no versions, so it is resolved as of the last commit (openai 2.15.0, numpy 2.4.1).
   The build worked the first time. It took 10 minutes on a slow line with a parallel 4.7 GB download.
4. **Part A.** `docker/scripted_llm.py` is a small local server that recognises which agent is asking. TaskLLM first
   prints a wrong hard-coded plan, as in Fig. 1 of the paper. SteerLLM asks for a search, and TaskLLM returns a program
   from `docker/solvers`. In the negative control the wrong plan is accepted at once. The scripted CheckLLM does not
   check anything. Five programs were written, and all worked in the first run.
5. **Part B.** llama.cpp b13636 on a Quadro P3000 (5.1 GB used, about 11 tokens/s for each of two parallel
   requests). The container has no network, because the model writes programs that are then executed.
   - Session 1 (58 min, our time limit): full method on Gridworld and BoxNet v2, 0 correct in 8 finished
     evaluations. Several programs stopped at `No module named 'sympy'` or `'networkx'`. The requirements do not list them,
     but the prompts ask for "symbolic computing".
   - sympy, networkx and scipy were therefore added to the image, **after seeing those failures**, and Code Answer was
     moved before the method.
   - Session 2 (58 min, same limit): Code Answer on the 42 planned evaluations (iteration 0 of every configuration), then the
     method until the limit. Answers stored in session 1 were reused where the prompt was identical.
6. **Checks of the upstream code**, described at the end.

## Second check on another machine

The image was built again from this branch and part A was run on 2 CPU cores: two runs with the files as first tested
and two with the final files, all with 385/385 correct plans accepted and 385/385 wrong plans rejected. Part B was not
repeated. One file changed: the wrong plan of the BoxNet v2 control was "initial state, then goal state". This is a
correct one-step plan for one problem that the released loop does not reach, so all boxes now also leave the grid.

## Result

Part A, last run of the second check (the machine had other jobs, so the times are not a benchmark):

```
[demo] search   blocksworld  correct  70/70  result folders  18     11.0 s
[demo] search   boxlift      correct  70/70  result folders  70     22.7 s
[demo] search   boxnet_v2    correct  70/70  result folders  60      9.3 s
[demo] search   gridworld    correct  35/35  result folders  30     11.5 s
[demo] search   boxnet1      correct 140/140 result folders 140     48.2 s
[demo] trivial  blocksworld  correct   0/70  result folders  18      6.4 s
[demo] trivial  boxlift      correct   0/70  result folders  70     12.3 s
[demo] trivial  boxnet_v2    correct   0/70  result folders  60      4.9 s
[demo] trivial  gridworld    correct   0/35  result folders  30      6.9 s
[demo] trivial  boxnet1      correct   0/140 result folders 140     23.2 s
[demo] RESULT: PASS (framework self-test: search programs 385/385 correct, wrong plans 0/385 accepted)
```

Success rates side by side (Table I of the paper, GPT-4o):

| Task | Paper: Code Answer | Paper: method | B: Code Answer, Qwen 7B | B: method, Qwen 7B | A: hand-written programs |
| --- | --- | --- | --- | --- | --- |
| BoxNet (v2 files) | 68.3 % | 74.2 % | 0/7 | 0/6 | 70/70 |
| Blocksworld | 0.4 % | 48.2 % | 0/14 | 0/1 | 70/70 |
| BoxLift | 9.3 % | 17.6 % | 0/14 | 0/2 | 70/70 |
| Gridworld | 46.7 % | 63.6 % | 1/7 | 0/2 | 35/35 |

Column A is not a success rate of the method: no model wrote those programs. It shows that the problems are solvable
within the time limits and that the validators accept correct plans.

In part B the paper's question, whether the method beats Code Answer, stays open. The stand-in is at the bottom of the
scale and only 11 of 42 method evaluations finished: 6 BoxNet, 1 Blocksworld, 2 BoxLift and 2 Gridworld. The one solved
problem (Gridworld 6x6, sample 1) was not reached by the method. No method run ended with "Return Answer"; all used
every round. The Code Answer programs mostly ran but gave plans that were wrong, incomplete or not in the requested
format. Others stopped with an `IndexError` or `KeyError`, and two ran out of time.

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/yongchao98__Code-as-Symbolic-Planner.git
cd yongchao98__Code-as-Symbolic-Planner
docker build -t osrr/yongchao98__code-as-symbolic-planner:demo .

# Part A: about 3 min on 2 cores, no GPU, no network
docker run --rm --network none osrr/yongchao98__code-as-symbolic-planner:demo

# Part B: model of 4.7 GB; several hours on a Quadro P3000. A stopped run continues from the stored answers.
mkdir -p models out
curl -fL -C - -o models/qwen2.5-coder-7b-instruct-q4_k_m.gguf \
  https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct-GGUF/resolve/main/qwen2.5-coder-7b-instruct-q4_k_m.gguf
docker run --rm --network none --gpus all -e NVIDIA_DRIVER_CAPABILITIES=all --user "$(id -u):$(id -g)" \
  -v "$PWD/models:/models:ro" -v "$PWD/out:/out" -e DEMO_OUT=/out \
  osrr/yongchao98__code-as-symbolic-planner:demo docker/run_llm.sh --iterations 1 --workers 4 --memory 2 \
  --tasks blocksworld,boxlift,gridworld,boxnet_v2
```

## Limitations / notes

- GPT-4o, Claude and Mistral were not used. A user with a key can run the upstream script, preferably in a container,
  because it executes programs written by the model.
- Part B differs from the paper in the model, a limit of 2048 tokens per answer (upstream 8000), a 24k context, a
  2 GiB memory limit per program, and other jobs on the same machine. No prompt exceeded the context in session 2.
- Not covered: motion planning, 3D simulation, real robots, SayCan, HMAS-2, Code Interpreter, the two ablations.
- Findings in the upstream code. The first three were counted with the questions that the demo stores:
  - **BoxNet v2: 6 different problems in 70 samples.** `generate_question_samples` saves a growing list, so file `k` holds
    samples 0 to `k`. The runner reads element 0 (`run_Boxnet_v2_RoboSteer_test.py:343`), which is the same in the
    20 files of a grid size. The last elements of the 120 files are all different. With `samples[-1]` the loop
    evaluates 60 different problems.
  - **Blocksworld: 18 different problems in 70 samples** with one code block per answer. The dataset index (`index`,
    line 141) is overwritten by `for index, code_string in ...` (line 257). After the first sample of each pass it is
    the number of the last code block, so 0 for one block. With another name in the inner loop: 70 problems. In the
    authors' earlier CodeSteer code the index loop is the inner one, and there the same name does no harm.
  - **Gridworld: 30 different problems in 35 samples.** Two configurations are 5x5 and share file names; the files hold
    the one with 6 goals. In BoxNet v2 the two 2x8 configurations share names in the same way (60 of 70 above).
  - The requests use temperature 0 and the paper does not mention repeated trials in these tasks, but we cannot
    exclude that repetitions are intended.
  - If a program times out after writing to stderr, the benchmark stops with `TypeError: can't concat str to bytes`
    (reproduced with the unchanged Gridworld and BoxLift loops, for example `run_Gridworld_RoboSteer_test.py:418`).
    Python returns `TimeoutExpired.stderr` as bytes also with `text=True`. Without stderr output the loop goes on.
    The demo decodes the text from outside.
  - The final run appends `print(result)` to the program. In Gridworld, a program that prints a bare list and has a
    variable called `result` then prints two lists and is judged "Empty plan". This happened with one program in part B
    (its path was also wrong, so the count does not change).
  - The main script evaluates 70 or 35 samples per task and allows 2 guidance rounds (3 in Gridworld). The paper says
    140 samples per task and 3 rounds.
- Which problems and loops were used for the tables of the paper is not known to us.
