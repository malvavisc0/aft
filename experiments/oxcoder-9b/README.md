# OxCoder-9B Quantization — GPTQ Int4 (shipped)

**Date:** 2026-09-14
**Status:** Int4 complete and published. Third shipped artifact on the
hybrid `qwen3_5` architecture.

Artifact: https://huggingface.co/malvavisc0/OxCoder-9B-gptq-int4 (public)

## 1. Objective

Quantize [`OrionLLM/OxCoder-9B`](https://huggingface.co/OrionLLM/OxCoder-9B)
(revision `2419e16b3e3cc00606ec1e5507de227867baa789`, pinned) — an
agentic-coding distillation built from Qwen3.5-9B (Fable-5.1 / GLM-5.3
traces over Claude Code, OpenCode, Codex) — into GPTQ Int4 and publish
it publicly.

Same `qwen3_5` hybrid architecture as the two prior runs (Qwopus,
Qwen3.8-9B): multimodal `Qwen3_5ForConditionalGeneration`, 32 text
layers (24 GatedDeltaNet + 8 full attention), vision tower, MTP layer,
262k context, no top-level `rope_parameters`. No fine-tuning — upstream
is already agentic-distilled.

## 2. Recipe

| | |
|---|---|
| Quantize host | omnitron (NVIDIA GB10, sm_121, aarch64, 128 GB unified) |
| Serve/bench host | local workstation (RTX A5000 16 GB, sm_86) |
| Quantizer | gptqmodel 7.3.4, torch 2.13.0+cu130, transformers 5.15.0 |
| Method | GPTQ Int4, group size 128, `desc_act` |
| Calibration | 256 rows: 128 `nvidia/OpenCodeReasoning` (split_0 CoT), 128 `nvidia/Nemotron-Agentic-v1` (interactive_agent); seq len 4096 |
| Chat template | froggeric **v22.5** from [froggeric/Qwen-Fixed-Chat-Templates](https://huggingface.co/froggeric/Qwen-Fixed-Chat-Templates) for calibration **and** shipped (user decision — overrides the bundled v21.3; v22.5 defaults `reasoning_effort=medium`, zero injected tokens) |
| Coverage | `--allow-partial-coverage` (vision tower only) |

Calibration mix note: math (OpenMathReasoning) was dropped — the model's
serving distribution is code reasoning + agentic tool-use; math is
off-distribution for a coding model. `--mix coder` added to
`scripts/prepare_reasoning_calibration.py` (default `reasoning` behavior
unchanged).

## 3. Results

- **Coverage:** 200/359 linear modules quantized (200 text, 159 vision
  skipped by design). Zero text-stack modules unquantized.
- **Quality (quant_log.csv, 200 rows):** mean per-layer loss
  **2.34e-5**, worst **1.09e-4** — on par with Qwen3.8-9B (2.28e-5 /
  1.09e-4), better than the Qwopus baseline (4.2e-5 / 1.9e-4).
- **Size:** 8.1 GB (vs 18.8 GB BF16 source), 3 safetensors shards.
- **Sanitizer:** removed spurious top-level `rope_parameters` and
  `offload_to_disk_path` from both config files.
- **Provenance:** `aft_provenance.json` records pinned revision,
  256/256 samples, seq_len 4096, chat_template_applied true.
- **Template:** v22.5 shipped (`chat_template.jinja`, md5-matched to the
  source pull; the bundled v21.3 carried by `copy_auxiliary_files` was
  replaced post-save).

## 4. Smoke serve + probe + benchmark (RTX A5000 16 GB)

Served locally with vLLM 0.28.0, `gptq_marlin`, `--max-num-seqs 10`,
`--max-model-len 32768` (KV headroom on 16 GB), explicit
`--chat-template` (vLLM does not auto-load the sibling file),
`--enable-auto-tool-choice --tool-call-parser qwen3_xml`. Model loads
in 8.13 GiB; loads and serves fine on plain sm_86 — no GB10 dependency.

**Behavioral probe** (`scripts/eval_reasoning_probe.py --profile coder`):
**5/5 passed** — 3 GSM8K-style problems correct with closed think
blocks, Kadane's function exec-verified correct (incl. all-negative
case), tool call parsed (`get_weather(city=Paris)` XML). Generations:
`experiments/oxcoder-9b/eval_gptq_int4.json`.

Two probe-side findings from the run:

1. `AutoTokenizer.from_pretrained` needs the filesystem path while vLLM
   rejects it when `--served-model-name` is set — added `--served-name`
   to decouple the two.
2. OxCoder thinks *much* longer than Qwen3.8-9B: it hit the 8192-token
   cap mid-think on a GSM8K problem (reasoning was correct, just
   unfinished). Probe cap raised to 16384. Also, models draft code then
   show usage examples — `_extract_code` now picks the last fenced
   block *defining the target function*.

**Benchmark** (`sparkrun-recipes/scripts/bench_tps.py`, short coding
probe, T=0, thinking off, streamed, 5×512 tokens):

| Probe | TTFT | Decode |
|---|---|---|
| Short coding probe | 0.06 s | **45.4 tok/s** (±0.1 across 5 runs) |
| Depth probe (~31k hostile codebase) | 17.0 s prefill | **39.7 tok/s** |

## 5. Execution notes

- The aft checkout on omnitron had been deleted since the Qwen3.8 run —
  re-cloned and `uv sync`ed; both code commits were pushed to master
  first so omnitron ran the exact reviewed code.
- omnitron now hosts a production root-owned vLLM stack
  (Qwen3.8-Flash-Next-NVFP4) — the smoke serve there failed its default
  memory check (108/121 GB free vs 0.92 utilization request). Probe and
  benchmark were moved to the local workstation (per user instruction);
  8.1 GB Int4 fits a 16 GB A5000 with 32k context.
- FP8 is not attempted — blocked at vLLM serving for this exact
  architecture (mixed-precision GDN fused projections), documented in
  `experiments/qwen3.8/README.md` §3.

## 6. Files

- `scripts/prepare_reasoning_calibration.py` — `--mix coder` option
- `scripts/eval_reasoning_probe.py` — `--profile coder` + probe fixes
- `experiments/oxcoder-9b/chat_template.jinja` — froggeric v22.5
- `experiments/oxcoder-9b/calibration_coder_agentic.jsonl` — 256 rows
  (on omnitron)
- `experiments/oxcoder-9b/eval_gptq_int4.json` — probe generations
- Hub repo: `malvavisc0/OxCoder-9B-gptq-int4` (16 files, public)
