#!/bin/bash
# Terminal-Bench core 0.1.1, 80 tasks, one attempt each, 2 concurrent, with
# atomsh driving Qwen4-35B-A3B (FP8).
#
# The model is served with vLLM on an RTX PRO 6000 Blackwell and reached
# through atomgpt.org, which lists it as rtx.qwen4-35b-a3b. The server ran:
#
#   vllm serve Qwen/Qwen4-35B-A3B-FP8 --served-model-name qwen4-35b-a3b \
#     --max-model-len 34816 --max-num-seqs 16 --enable-prefix-caching \
#     --reasoning-parser qwen4 --enable-auto-tool-choice \
#     --tool-call-parser qwen4 \
#     --speculative-config '{"method":"mtp","num_speculative_tokens":3}'
#
# tb_agents/atomsh_agent.py is a Terminal-Bench "installed agent": the harness
# installs atomsh into every task container and runs one non-interactive
# prompt carrying the task instruction. A task counts as resolved only if
# every pytest assertion in it passes, so there is no partial credit.
#
# The setup script falls back to a uv-managed Python 3.12 when the task image
# ships an older interpreter: atomsh needs >= 3.10, and five task images
# (fix-pandas-version and four swe-bench tasks) carry 3.8 or 3.9, where pip
# finds nothing to install and the agent is silently absent.
#
# Two concurrent rather than four: each task builds its own image, and the
# BuildKit cache they leave behind is not removed by --cleanup. At four it
# filled a 1 TB disk; prune it (docker builder prune -f) if space runs low.
#
# version= is pinned: without it the setup script asks pip for
# atomsh==latest, which is not a valid requirement. Set ATOMSH_API_KEY, or
# log in first with `atomsh login`.
pip install terminal-bench==0.2.18

PYTHONPATH=. tb run \
  --dataset terminal-bench-core==0.1.1 \
  --agent-import-path tb_agents.atomsh_agent:AtomshAgent \
  -k source=pypi \
  -k version=2026.9.3 \
  -k model_name=rtx.qwen4-35b-a3b \
  --n-concurrent 2 \
  --n-attempts 1 \
  --output-path runs/atomsh_qwen4
