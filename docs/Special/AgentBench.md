# AgentBench

Terminal agents on Terminal-Bench core 0.1.1: 80 hand-written tasks covering
compilation, server setup, system administration, data science and security.
Each task hands the agent an instruction and a Docker container, and is graded
by pytest assertions run against the final container state. A task counts as
resolved only if **every** assertion passes, so there is no partial credit, and
accuracy is simply the fraction of the 80 tasks resolved.

Every entry here is **one attempt per task**. The third-party submissions each
ran five trials; the first trial is used so that all entries are measured the
same way, and the five-trial mean is recorded in each entry's `metadata.json`
(it moves the numbers by at most about two points).

Two things worth knowing before reading the table. No published agent solves
more than about two thirds of these tasks, so the practical ceiling is ~0.64
rather than 1.0. And some tasks penalise an agent for reasons unrelated to
skill - one grader could not decode the video codec an agent legitimately
chose, failing a task whose output was otherwise correct.

Two atomsh entries are listed, one per model, both driven by the same
adapter. Atomsh with Qwen4-35B-A3B (FP8, served with vLLM on one RTX PRO 6000
Blackwell) resolves 42 of 80, 0.525; with gemma-4-26b it resolves 23 of 80,
0.2875.

Not every task in the gemma-4-26b entry was attempted. Atomsh requires
Python 3.10 or newer, and five task images ship 3.8 or 3.9
(fix-pandas-version and swe-bench astropy-1, astropy-2, fsspec and
langcodes). There pip finds no installable release, the agent is absent, and
the task scores zero with no tool call made. The adapter now installs atomsh
into a uv-managed Python 3.12 in that case, leaving the task's own interpreter
untouched. The Qwen4 entry was measured with that fix and resolves all five;
gemma-4-26b is no longer served, so its entry could not be rerun and its five
zeros stand. Separately, nine tasks in the first gemma-4-26b run were refused
by an account rate limit before the agent made a single tool call; those nine
were rerun once the limit was lifted and three of them resolve, which is the
difference between 0.25 and 0.2875.

Three tasks can no longer be built by anyone, so every new run scores them
zero: fix-git clones a GitHub repository that has since been deleted, and
qemu-startup and qemu-alpine-ssh install Debian bullseye-security packages
that now return 404. The third-party rows were measured before either broke.

## Reproducing these numbers

The atomsh Qwen4 entry, end to end:

```bash
pip install terminal-bench==0.2.18
git clone https://github.com/atomgptlab/jarvis_leaderboard
cd jarvis_leaderboard/jarvis_leaderboard/contributions/atomsh_qwen4_35b_a3b

export ATOMSH_API_KEY=...        # or: atomsh login
PYTHONPATH=. tb run \
  --dataset terminal-bench-core==0.1.1 \
  --agent-import-path tb_agents.atomsh_agent:AtomshAgent \
  -k source=pypi -k version=2026.9.3 -k model_name=rtx.qwen4-35b-a3b \
  --n-concurrent 2 --n-attempts 1 \
  --output-path runs/atomsh_qwen4
```

Each task builds its own Docker image, and the build cache they leave is not
removed by the harness's cleanup; over a full run it grows by tens of GB, so
keep space free or run `docker builder prune -f` between tasks.

`tb_agents/atomsh_agent.py` in that directory is the whole adapter: it installs
the agent into each task container and runs one non-interactive prompt.
Swapping `--agent-import-path` for `-a claude-code`, `-a goose` or any other
harness reproduces the comparison rows the same way.

## Where the comparison data comes from

The third-party rows are not our measurements. They are recomputed from the
per-task `results.json` files that each team published as a condition of
submitting to the official leaderboard:

<https://github.com/laude-institute/terminal-bench-leaderboard/tree/main/results/terminal-bench-core%400.1.1>

Each entry's `metadata.json` links to its own source directory there, so any
row can be traced back to the trajectories it came from. Only the scores are
reproduced here; the trajectories stay in the upstream repository.

Reference: [Terminal-Bench](https://www.tbench.ai) ·
[harness](https://github.com/laude-institute/terminal-bench) ·
[run logs](https://github.com/laude-institute/terminal-bench-leaderboard)

<!--benchmark_description-->

<!--table_content-->
