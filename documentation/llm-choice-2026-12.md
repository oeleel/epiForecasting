# LLM choice for Rivanna (survey, 2026-12-08)

Todo item 4 of the week of 2026-11-23: pick one or two open-weight models larger than `qwen3:8b` that fit
a Rivanna GPU, for a self-hosted loop with no external cost. This is a desk survey: nothing below has
been run on Rivanna yet. Each claim carries its source; the two claims the recommendation rests on (the
model exists; vLLM no longer supports V100) were checked a second time.

## Hardware and the constraint that decides it

`bii-gpu` has 12 nodes of 4x V100 32 GB (compute capability 7.0) and one node of 8x A100 (memory per GPU
not documented for `bii-gpu`; check with `nvidia-smi --query-gpu=name,memory.total --format=csv`).

**Current vLLM does not support the V100.** vLLM 0.19.1 is the last release whose install docs list
compute capability 7.0 [1]; from 0.20.0 (April 2026, PyTorch 2.11, CUDA 13.0) the docs require 7.5 or
higher [2][3], and a user report confirms 0.20.0 fails on V100 [4]. On V100, vLLM 0.19.1 supports GPTQ,
bitsandbytes and GGUF, but not AWQ, Marlin or FP8 [5]. Ollama supports compute capability 5.0 and up,
lists the V100 [6], and accepts a JSON schema in `format` [7]. So on V100 the practical server stays
Ollama, which `scripts/slurm/llm.sbatch` already uses; vLLM belongs on the A100 node.

This also retires the older plan in `.claude/CLAUDE.md` (Qwen 2.5 72B AWQ on vLLM): AWQ does not run on
V100 in vLLM, and newer models are stronger at the same or smaller size.

## Update after checking Rivanna (2026-12-08): the A100 node is not ours

The `bii-gpu` A100 node (`udc-an26-1`, 8x A100) is held by a daily reservation, `bi_fox_dgx`, that runs
08:00 to 07:59 every day for the `bii_dsc` accounts only, so `nssac_students` jobs never start there (a test
`srun` was refused: "Required node not available"). The general `gpu` partition accepts our account, but
`sbatch --test-only` estimates for a 2-hour, 1-GPU job were: A100 40 GB about 30 hours, RTX Pro 6000 96 GB 5
days, B200 7 days, A6000 17 days, A40 26 days. The V100s on `bii-gpu` start at once.

So the practical path is the V100 with Ollama, which the job template already uses. The recommendation
below changes accordingly: test **Qwen3.8-27B (Q4, about 18 GB) under Ollama on one V100** first; if its
attention kernels fail on the V100, fall back to **Qwen3-32B under Ollama (Q4)** or vLLM 0.19.1 in FP16 across
4 V100s. Keep the A100 commands for a later, queued run.

## First comparison on Rivanna (2026-12-09)

Jobs 24160577 (`qwen3:8b`) and 24160578 (`qwen3.8:27b`, Q4), both on Ollama 0.40.21 on one V100 each,
same commit (`ef4351f`, with the repeat guard), same data snapshot, `agent improve` on `xgboost_direct`
with 52 locations at three cutoffs. WIS on the scored weeks (in-sample: the loop keeps its best iteration
on the weeks it is scored on, so these are not held-out numbers):

| Cutoff | Baseline | `qwen3:8b` best | `qwen3.8:27b` best |
|---|---|---|---|
| 2025-11-29 | 123.6 | 105.9 (-14.3%) | 106.1 (-14.2%) |
| 2025-12-27 | 131.1 | 131.1 (no gain) | 125.7 (-4.1%) |
| 2026-01-24 | 102.7 | 99.3 (-3.3%) | 78.4 (-23.6%) |
| Mean change | | -5.9% | -14.0% |
| Retrains | | 10 | 14 |
| Wall time | | 10 min | 31 min |

- Both models returned valid JSON every time (no repair retries) and neither repeated a failed action.
- The 27B model tried more kinds of action (target transform, tree depth, regularization, floor); the
  largest gain, the sqrt target transform at 2026-01-24, came from that wider search.
- One sample per cutoff and per model, so the difference is suggestive, not established. The next step is
  the same three cutoffs with 2 to 3 repeats per model, scored held-out.

## Candidates

| Model | Size (total / active) | Licence, release | 1x V100 32 GB | 4x V100 | A100 |
|---|---|---|---|---|---|
| Qwen3.8-27B (dense) | 27B | Apache-2.0, Aug 2026 [8] | Ollama Q4, about 18 GB [9]; its new attention kernels on V100 unverified | vLLM 0.19.1 FP16, TP4; same kernel question | 80 GB: BF16 on one GPU. 40 GB: official FP8 on one GPU (tight) or BF16 on two [10] |
| Qwen3-32B (dense, standard attention) | 32.8B | Apache-2.0, 2025 [11] | GPTQ Int4 | vLLM 0.19.1 FP16, TP4: the safest V100 option | 80 GB: BF16 on one GPU |
| Qwen3.6-35B-A3B (MoE) | 35B / 3B | Apache-2.0, Apr 2026 [12] | Ollama, about 23 GB [13] | FP16 about 70 GB | 80 GB: FP8 preferred |
| Qwen4-35B-A3B (MoE) | 35B / 3B, 57B stored [14] | Apache-2.0, 4 Dec 2026 [15] | No (Q4 is 37 GB) [16] | Ollama split only | BF16 114 GB: two 80 GB GPUs |
| gpt-oss-120b (MoE) | 117B / 5.1B, MXFP4 [17] | Apache-2.0, Aug 2025 | No | No (no Marlin on Volta) [5] | 80 GB on one GPU; Ampere support marked ongoing [18] |
| Gemma 4 31B (dense) | 31B | Apache-2.0, Apr 2026 [19] | Int4 | FP16 overflow bug reported [20] | 80 GB: BF16 on one GPU |

Not evaluated: Llama, DeepSeek distills, GLM. Mistral Small 4 (119B / 6.5B) is too large for V100 [21].
Note that `qwen3.8` (version 3.8) is a different model from the current `qwen3:8b` (8 billion parameters).

## Recommendation

1. **Qwen3.8-27B on the A100 node with current vLLM.** It is the newest dense Qwen at this size, it has an
   official FP8 build for a 40 GB A100, and it is the same family as `qwen3:8b`, so the prompts should
   carry over. Qwen4-35B-A3B is four days old; evaluate it later.
2. **Fallback on V100: Qwen3-32B in FP16 across 4 GPUs with vLLM 0.19.1**, because its standard attention
   avoids the unverified kernel path. If a short test shows Ollama runs Qwen3.8 on one V100, prefer that:
   it needs no vLLM pin and fits the existing job template.

Serve commands to try (not yet run on Rivanna):

```bash
# A100 80 GB (40 GB: Qwen/Qwen3.8-27B-FP8 on one GPU, or BF16 with --tensor-parallel-size 2)
vllm serve Qwen/Qwen3.8-27B --tensor-parallel-size 1 --max-model-len 16384 \
  --reasoning-parser qwen3 --structured-outputs-config.backend xgrammar \
  --limit-mm-per-prompt '{"image":0,"video":0}'

# 4x V100 fallback
pip install vllm==0.19.1
vllm serve Qwen/Qwen3-32B --dtype half --tensor-parallel-size 4 \
  --max-model-len 16384 --reasoning-parser qwen3 --structured-outputs-config.backend xgrammar
```

Requests would add `response_format={"type": "json_schema", ...}` and
`chat_template_kwargs={"enable_thinking": false}` [22]; with Ollama the schema goes in `format`. Constrained
JSON decoding would also remove most of the repair retries `qwen3:8b` needs today.

## Next checks (need Rivanna)

- Memory per A100 on `bii-gpu`.
- One `agent improve` run with the chosen model against the same run on `qwen3:8b`: proposal quality,
  valid-JSON rate, final WIS (todo item 4).
- Not verified at all: Qwen3.8's attention kernels on V100, xgrammar on V100, and every command above.

## Sources

[1] https://docs.vllm.ai/en/v0.19.1/getting_started/installation/gpu/
[2] https://github.com/vllm-project/vllm/releases/tag/v0.20.0
[3] https://docs.vllm.ai/en/latest/getting_started/installation/gpu/
[4] https://discuss.vllm.ai/t/support-for-v100-sm-70-on-vllm-0-20/2605
[5] https://docs.vllm.ai/en/v0.19.1/features/quantization/
[6] https://docs.ollama.com/gpu
[7] https://docs.ollama.com/capabilities/structured-outputs
[8] https://huggingface.co/Qwen/Qwen3.8-27B
[9] https://ollama.com/library/qwen3.8
[10] https://recipes.vllm.ai/Qwen/Qwen3.8-27B
[11] https://huggingface.co/Qwen/Qwen3-32B
[12] https://huggingface.co/Qwen/Qwen3.6-35B-A3B
[13] https://ollama.com/library/qwen3.6
[14] https://huggingface.co/Qwen/Qwen4-35B-A3B
[15] https://technode.com/2026/12/04/alibaba-opens-qwen4-35b-a3b-with-multimodal-input-and-million-token-context/
[16] https://ollama.com/library/qwen4
[17] https://openai.com/index/introducing-gpt-oss/
[18] https://recipes.vllm.ai/openai/gpt-oss-120b
[19] https://blog.google/innovation-and-ai/technology/developers-tools/gemma-4/
[20] https://github.com/vllm-project/vllm/issues/40290
[21] https://mistral.ai/news/mistral-small-4/
[22] https://docs.vllm.ai/en/v0.19.1/features/structured_outputs/
