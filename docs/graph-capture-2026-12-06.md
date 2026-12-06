# NPU graph capture on torch_npu 2.9 — 2026-12-06

## Conclusion

The full Nemotron 3.5 ASR streaming encoder captures on Ascend 910B4 with
**torch 2.9.0 / torch_npu 2.9.0 / CANN 9.2.1**. Batches 1–4 are captured for
`--max-batch-size 4`, graph replay matches eager text, and the graph steady
window is ~0.025–0.031 s vs ~0.078–0.082 s eager.

This is the model path, not the bare probe. The model's SDPA call goes through
Transformers' `attention_interface` with `attention_mask=None` and
`position_bias=matrix_bd` (the #4445 change), which is capture-safe on this
stack. The probe's direct bool-mask
`F.scaled_dot_product_attention(..., attn_mask=bool_mask)` still fails at
`AclmdlRICaptureEnd` 107025, and a failed probe capture leaves the process
unusable. That legacy path is not what the model uses.

## Environment

| Item | Value |
|---|---|
| NPU | 1× Ascend 910B4 (A2, 32 GB HBM), `ASCEND_VISIBLE_DEVICES=3` |
| CANN | 9.2.1 |
| torch / torch_npu | 2.9.0+cpu / 2.9.0 (`git_version 12d689a0…`) |
| transformers | 5.19.0 |
| sglang / sglang-omni | 0.5.23 / fork `feat/nemotron35-asr-npu-graph` `9bac0c8` |
| Python | 3.11.18 |
| model | `/opt/atomgit/models/nemotron-3.5-asr-streaming-0.6b` |

Keep `TBE_PARALLEL_COMPILER=0`, `TBE_OP_PARALLEL_COMPILER=0`,
`MAX_COMPILE_CORE_NUMBER=1`, `TASK_QUEUE_ENABLE=1`, `PER_STREAM_QUEUE=1`.

## Code state

The PR branch is rebased onto `main` `a1af4a2e` and carries three commits:

- `0cadb50` — add `npu` to `GRAPH_CAPTURE_DEVICE_TYPES`; pin `sdpa` for NPU
  graph capture;
- `0a20ab38` — tests;
- `9bac0c8` — per-bucket capture fallback, the fallback unit test, and the
  pre-commit lint fixes.

The fallback mirrors `qwen3_asr`: `capture_all()` calls `capture_batch()` for
each batch size; a failed bucket is logged into `failed_batches` and that
bucket runs eager, while the other buckets keep their graphs. The runtime
already checks `captured_batches.get(...) is None` and uses eager, so no
runtime change was needed.

No `torch_npu >= 2.10` gate was added: on this 2.9 stack the model path
captures, so a gate would disable a working path.

## Graph vs eager (2.9)

`query_to_draw.wav`, 5 windows, steady windows exclude the first:

| Concurrency | eager median (p95) | graph median (p95) | graph/eager | captured |
|---|---|---|---|---|
| c1 fp32 | 0.0818 s (0.0935) | **0.0280 s (0.0344)** | 2.9x | `[1]` |
| c2 fp32 | 0.0779 s (0.0845) | **0.0293 s (0.0359)** | 2.7x | `[1,2]` |
| c4 fp32 | 0.0775 s (0.0934) | **0.0310 s (0.0375)** | 2.5x | `[1,2,3,4]` |
| c2 bf16 | 0.0820 s (0.0876) | **0.0251 s (0.0311)** | 3.3x | `[1,2]` |

First window: eager 15.33 s (c1 fp32), 14.86 s (c2 fp32), 14.97 s (c4 fp32),
40.11 s (c2 bf16); graph 0.077 / 0.123 / 0.073 / 0.079 s. Capture happens
before streaming, so the graph numbers are streaming window times; the eager
numbers include the first-window TBE compile. Every run produced
`What is happening in this video` and `texts_match: true`.

Logs: `/tmp/opencode/perf_c*_*.log`.

## Accuracy (2.9)

FLEURS en/de/ja/zh, 4 clips per locale, peak-normalized, offline
`model.generate`. The current branch reproduces the #4445 table exactly:

| Locale | fp32 WER | bf16 WER |
|---|---|---|
| en_us | 0.0147 | 0.0147 |
| de_de | 0.1314 | 0.1410 |
| ja_jp | 0.1418 | 0.1396 |
| cmn_hans_cn | 0.4966 | 0.5335 |
| **overall** | **0.1961** | **0.2072** |

fp32/bf16 exact transcript matches: **11/16**, the same as the #4445 run.
Output: `/tmp/opencode/parity_29.json`.

## Fallback tests

- `test_failed_graph_bucket_stays_eager` (unit, host-independent): a fake
  `capture_batch` raises for batch 2; batches 3 and 1 are captured, batch 2 is
  in `failed_batches`, and a warning is logged.
- `pytest tests/unit_test/nemotron3_5_asr`: **62 passed, 6 skipped**.
- Real 2.9, no forced failure: capture `[1,2]`,
  `What is happening in this video`, graph/eager identical.
- Real 2.9, forced batch-2 failure (`--force-bucket 2`): capture `[1]`,
  `failed_batches [2]`, text identical to eager.
- `test_npu_encoder_graph_captures_the_streaming_batches`: **1 passed** on the
  910B4 pod with `NEMOTRON_MODEL_PATH` set.

The forced failure is raised before the NPU capture, so it tests the control
flow without poisoning the process. A real failed NPU capture can still leave
the process in a bad state; the fallback is best-effort for bucket-local
failures, not a cure for a poisoned process.

## Legacy probe caveat

`scripts/graph_capture/sdpa_capture_probe.py` `CASE=sdpa` still fails with
107025 on this stack. After that failure, an eager matmul fails with
`Offset increment outside graph capture encountered unexpectedly`, and a second
capture fails with `captures_underway.empty()`. Simple eager SDPA still works.
This is the legacy bool-mask v1/v2 path; it is not the path the model uses.

## PR status

[#5013](https://github.com/sgl-project/sglang-omni/pull/5013) head `9bac0c8`,
base `main` `a1af4a2e`, three files (+160/−62). The description was rewritten
to present this as the first working 2.9 version, without the earlier
2.9-vs-2.10 narrative.

CI on `9bac0c8`:

- green: `lint`, `quality`, `build-docs`, `doc-style-test`, `cpu-ci-gate`,
  `xpu-ci-gate`, `playback-test`, `test-layout`;
- red: `omni-ci-gate` only, "No CI label found".

No labels, reviewers, reviews or comments yet.

## Next steps

1. Ask a maintainer for `run-asr-ci` (or a model/stage label) and review
   (`ping1jing2`, `charliechenye`, `0xtoward`/`Ratish1`).
2. Close #4385 with the parity comment after #4445 merged.
3. Post the #4381/#4445/#5013 status on #4310.
4. The 910B4/A2 vs 910B3/A3 question is still open; raise it once with the
   #5013 review ping.
