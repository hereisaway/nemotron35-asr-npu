# Nemotron 3.5 ASR on Ascend NPU — workspace

Last updated: 2026-12-06

## Task

Bring `nvidia/nemotron-3.5-asr-streaming-0.6b` to Ascend NPU in SGLang-Omni, covering:

- offline transcription: `POST /v1/audio/transcriptions`
- native PCM streaming: `/v1/realtime`
- target hardware: 1× Ascend 910B3 (A2, 64 GB HBM), CANN 9.x

This is an **NPU-only** workstream. GPU (CUDA) support already exists in main;
XPU already has a recipe. Do not duplicate those paths.

## Where things stand (2026-12-06)

- **#4381 and #4445 are merged.** `charliechenye` merged
  [#4381](https://github.com/sgl-project/sglang-omni/pull/4381) at `4c76a6bc`
  on 2026-12-06 06:22 UTC (head `afa82294`, nine files, +192/−7);
  `0xtoward` merged [#4445](https://github.com/sgl-project/sglang-omni/pull/4445)
  at `a1af4a2e` on 2026-12-06 09:31 UTC (head `9a88a4f8`, three files,
  +70/−3). `main` is now `a1af4a2e`.
- **#5013 is open, not draft, and rebased.** The graph-capture PR was
  force-pushed onto `main` and marked ready for review at 2026-12-06 09:43 UTC.
  Head `0a20ab38`, two commits, two files (+45/−5), `ahead_by=2`,
  `behind_by=0`; GitHub reports `mergeable=true`, `mergeable_state=blocked`.
  No labels, reviewers, reviews or comments yet.
- **#5013 has two real red checks.** `lint` fails on the two
  `_attn_implementation` assignments in `model_runner.py` and the two matching
  assertions in `test_model_runner.py` (`leading-underscore-names`), plus the
  `if` without `else` at `model_runner.py:115` (`if-else-required`).
  `omni-ci-gate` fails with "No CI label found". Everything else that ran is
  green; the cancelled runs are from the force push, not failures.
- **#5013's default-on claim needs a gate.** The diff adds `npu` to
  `GRAPH_CAPTURE_DEVICE_TYPES`, `NpuDeviceGraphBackend` is returned
  unconditionally, and `stages.py` defaults `enable_encoder_cuda_graph=True`.
  On torch_npu 2.9 capture raises in
  `NemotronStreamingEncoderGraphRunner.__init__`, so the current diff does
  change the 2.9 default and can fail startup. The PR body says it does not;
  either add a `torch_npu >= 2.10` gate or fall back to eager. This is the main
  review risk.
- **Bookkeeping is pending.** #4385 is still open after #4445 merged; it needs
  the parity comment and close. #4310 has no merge-status comment yet. The
  910B4/A2 vs 910B3/A3 question is still unanswered, but #4381 merged on 910B4
  evidence, so it should not block #5013.
- **Parity and graph results stand.** All 16 FLEURS clips transcribe after
  #4445; corrected fp32 parity is 0.196 overall against the GGUF 0.136. Graph
  capture works on torch_npu 2.10 with `sdpa`: steady windows ~0.025–0.038 s
  vs ~0.075–0.102 s eager, identical texts, fp32 c1/c2/c4 and bf16 c2
  ([docs/graph-capture-2026-12-05.md](docs/graph-capture-2026-12-05.md)).
- **Everything here is reproducible from a fresh pod** with
  `scripts/step0/restore_env.sh` plus the commands in
  [docs/step0-report.md](docs/step0-report.md). Round 1 notes are in
  [docs/review-2026-11-24.md](docs/review-2026-11-24.md), round 2 in
  [docs/review-2026-12-05.md](docs/review-2026-12-05.md). Merge and PR status
  for this sync: [docs/status-2026-12-06.md](docs/status-2026-12-06.md).

## Step 0 status (2026-11-21)

Eager NPU bring-up is complete on 1x Ascend 910B4 (A2, 32 GB HBM). It was first brought up under an 8 GiB host-memory cgroup, where server `/v1/realtime` could not finish first-window TBE compilation. On a follow-up pod with a 64 GiB host-memory cgroup, `/v1/realtime` now passes end to end in fp32 and bf16 (`final='What is happening in this video'`) and the offline and streaming eager paths still reproduce the Step 0 transcripts. Details and commands: [docs/step0-report.md](docs/step0-report.md). Reproduction scripts: `scripts/step0/`.

The same 64 GiB pod also finished the remaining issue work:

- **Lifecycle** — slot reuse (A → empty B → A), interleaved sessions, mid-stream disconnect/reconnect and socket-close cancellation all pass warm. Closing the socket during the *first-window* compile surfaces a transient 30 s `session_open_timeout` on the next session; the server self-heals, and `response.cancel` is not implemented for native transcription sessions. `scripts/step0/realtime_lifecycle.py`.
- **M1 performance (eager, fp32)** — steady window cost is flat at ~0.07 s per 320 ms window from c1 to c4 (median 0.0758 / 0.0711 / 0.0698 s, p95 ≤ 0.0811 s); aggregate RTF 4.1x / 7.9x / 13.5x. A novel batch shape pays 14–15 s of TBE compilation on its first window. Peak host RSS 4.6 GB. `scripts/step0/bench_streaming.py`.
- **NPU graph capture** — at Step 0 (torch_npu 2.9) capture failed at `AclmdlRICaptureEnd` 107025 ("capture model contains a stream that was not joined to the origin stream") on both dedicated and current streams. Module bisect: conv/FFN/positions/projectors capture, the SDPA attention path does not, and `eager` attention captures on its own; the full encoder then hits a host↔device copy (`aclrtMemcpy` 107030). Decision at the time: keep the documented eager fallback. **Superseded on torch_npu 2.10 with `sdpa`; see [docs/graph-capture-2026-12-05.md](docs/graph-capture-2026-12-05.md).** `scripts/step0/npu_graph_probe.py`, `scripts/step0/npu_capture_encoder.py`, `scripts/step0/npu_capture_ops.py`.

Pinned stack: CANN 9.2.1, Python 3.11.18, torch 2.9.0+cpu, torch_npu 2.9.0, sglang 0.5.23 (source install with `pyproject_npu.toml`), sglang-omni `3b73fdf38` on fork branch `feat/nemotron35-asr-npu`, transformers 5.19.0, triton-ascend 3.2.0.

Two code changes were on `feat/nemotron35-asr-npu`: NPU streaming must synchronize through `has_device_streams`, and the realtime adapter must raise the shared audio-session `SessionLimits` (300 s operation timeout, 64 pending chunks) on NPU only. The NPU example config, docs and unit tests were in the same change. [#4381](https://github.com/sgl-project/sglang-omni/pull/4381) **merged** at `4c76a6bc` on 2026-12-06. `tests/unit_test/nemotron3_5_asr`: 59 passed, 5 skipped (re-run after the round-2 fixes). The merged head was `afa82294`, carrying the [review round 2](docs/review-2026-12-05.md) fixes.

The official SGLang 0.5.23 NPU manifest targets CANN 9.1.0, Python 3.12 and torch/torch_npu 2.10; this pod's combination is a bring-up stack, not the upstream-validated one. Keep `TBE_PARALLEL_COMPILER=0`, `TBE_OP_PARALLEL_COMPILER=0` and `MAX_COMPILE_CORE_NUMBER=1` unless the kernel cache is prewarmed.

## Multilingual parity status (2026-11-21, corrected)

The blank-transcript parity problem is fixed. Root cause: Transformers 5.19 `sdpa_attention_forward` converts any non-bool `attention_mask` to a boolean mask whenever `torch_npu` is importable, on any device. The model passes its relative-position bias matrix as that mask, so the conversion masks every position and self-attention returns zeros. The frontend, subsampling, positional encoding and layer-0 feed-forward match NeMo exactly. [PR #4445](https://github.com/sgl-project/sglang-omni/pull/4445) keeps the bias out of the conversion; details in [the investigation](docs/issue-4385-investigation-2026-11-21.md).

FLEURS en/de/ja/zh (4 clips each), peak-normalized, after the fix:

| Locale | GGUF vs FLEURS | fixed fp32 NPU | fixed fp32 CPU | old HF-NPU vs GGUF |
|---|---|---|---|---|
| en_us | 0.121 | **0.015** | **0.015** | 0.939 |
| de_de | 0.044 | 0.131 | 0.122 | 0.893 |
| ja_jp | 0.163 | **0.142** | **0.142** | 0.851 |
| cmn_hans_cn | 0.216 | 0.497 | 0.497 | 1.000 |
| overall | 0.136 | 0.196 | 0.194 | 0.921 |

- All 16 clips now transcribe on both paths (was 13/16 blank on NPU, 9/16 on CPU); fp32 and bf16 agree exactly on 11/16.
- bf16 after the fix: overall 0.207 (en_us 0.0147, de_de 0.1410, ja_jp 0.1396, cmn_hans_cn 0.5335). The four differing clips are bf16 rounding, not blanking, and the `attention_interface` + `position_bias` change did not move accuracy.
- `ja_jp` and `cmn_hans_cn` are character-level. The `de` and `zh` references contain Latin parentheticals and alternate name transliterations, which the character-level score counts as many errors; the transcripts themselves are close.
- The old 0.92 / 0.89 columns measured the all-zero attention output, not the model's accuracy.

Filed as issue [#4385](https://github.com/sgl-project/sglang-omni/issues/4385), fixed by [#4445](https://github.com/sgl-project/sglang-omni/pull/4445) and merged at `a1af4a2e` on 2026-12-06. Evaluation script: `scripts/step0/multilingual_parity.py`; per-clip JSON in [`docs/artifacts/2026-11-21/`](docs/artifacts/2026-11-21/README.md); probe scripts and the NeMo reference environment in [`scripts/investigations/issue-4385/`](scripts/investigations/issue-4385/README.md).

## Issue and tracking

- Dedicated issue: https://github.com/sgl-project/sglang-omni/issues/4310
  - Title: `[NPU] Nemotron 3.5 ASR on Ascend roadmap`
  - Status: open; **assigned to @ping1jing2 on 2026-11-19 17:35** (tracking owner, same pattern as #2076). Author @hereisaway is the implementer; co-assignee clarification is optional/pending.
- Claim comment on NPU roadmap: https://github.com/sgl-project/sglang-omni/issues/1597#issuecomment-7013697894
  - Requested: add to #1597 Models checklist, assign
  - Response: @ping1jing2 replied **"already done"** on 2026-11-19 17:40
  - #1597 checklist now contains: `- [ ] **Nemotron 3.5 ASR** (@hereisaway #4310 )`
  - Pinged: @ping1jing2 (assignee/owner), @wangyao-i (Qwen3-ASR NPU conventions)
- PR: https://github.com/sgl-project/sglang-omni/pull/4381
  - Title: `[NPU] Nemotron 3.5 ASR: eager execution and realtime session limits`
  - Status: **merged** by `charliechenye` at `4c76a6bc` on 2026-12-06 06:22 UTC
    (head `afa82294`, nine files, +192/−7). Approved at `afa82294`; labels
    `documentation`, `run-asr-ci`.
  - Body: motivation, validation matrix (fp32/bf16), c1/c2/c4 eager numbers, capture result, limitations, checklist.
  - Review round 1 (2026-11-23): `cocoa-liu` asked for the cookbook command to be
    broken with line breaks and for an NPU guard on the stream-sync test;
    `ping1jing2` asked to drop the model example from the installation guide.
    Addressed in `5234a42d`; consolidated reply:
    https://github.com/sgl-project/sglang-omni/pull/4381#issuecomment-7126184231
  - Review round 2 (2026-12-04, `charliechenye`, `CHANGES_REQUESTED`): keep the
    session-limit increase off CUDA/XPU/CPU and exercise the real
    `has_device_streams()` predicate. Both fixed in `1d3a17e`; see
    [docs/review-2026-12-05.md](docs/review-2026-12-05.md).
  - CI on the merged head: `lint`, quality and docs green; `omni-ci-gate`
    passed once the `run-asr-ci` label was added. The 2026-12-04 09:26
    CPU/XPU/Omni runs that ended in `startup_failure` were superseded.
- Fix PR for the parity bug: https://github.com/sgl-project/sglang-omni/pull/4445
  - Title: `[Fix][NPU] Nemotron 3.5 ASR: keep the relative-position bias out of the torch_npu SDPA mask conversion`
  - Status: **merged** by `0xtoward` at `a1af4a2e` on 2026-12-06 09:31 UTC
    (head `9a88a4f8`, three files, +70/−3). Approved at `9a88a4f8`; labels
    `bug`, `run-asr-ci`, `ci-approved`. `main` is now `a1af4a2e`.
  - Review round 1: `ping1jing2` asked for the `UPSTREAM.md` note to be rewritten
    as plain sentence-per-line prose. Addressed in `d94f0a9e`; consolidated reply:
    https://github.com/sgl-project/sglang-omni/pull/4445#issuecomment-7126183773
  - Review round 2 (2026-11-24, `Ratish1`, three comments): use
    `attention_interface` with `position_bias` for SDPA, compare SDPA with eager
    under a real mask, and replace the 5.13 `UPSTREAM.md` rule. All three fixed;
    see [docs/review-2026-12-05.md](docs/review-2026-12-05.md).
  - 2026-12-06 follow-up from `charliechenye` (refresh the body, confirm bf16 on
    a real checkpoint) was satisfied: the body carries the fp32/bf16 FLEURS
    table (overall 0.196 / 0.207) and the maintainer approved CI before merge.
- Graph-capture follow-up PR: https://github.com/sgl-project/sglang-omni/pull/5013
  - Title: `[Perf][NPU] Nemotron 3.5 ASR: enable encoder graph capture on Ascend`
  - Status: **open, ready for review, `blocked`** (2026-12-06). Rebased onto
    `main` `a1af4a2e` at 09:43 UTC; head `0a20ab38`, two commits, two files
    (+45/−5), `ahead_by=2`, `behind_by=0`. No labels, reviewers, reviews or
    comments yet. Explicitly **not** a fix for #4385 (that is #4445) or for the
    generic NPUGraph stream issue (Ascend/pytorch#199, Ascend/op-plugin#8).
  - Red checks: `lint` (`leading-underscore-names` on `_attn_implementation` at
    `model_runner.py:119,120` and `test_model_runner.py:320,321`;
    `if-else-required` at `model_runner.py:115`) and `omni-ci-gate` ("No CI
    label found"). Everything else that ran is green.
  - Main risk: adding `npu` to `GRAPH_CAPTURE_DEVICE_TYPES` makes capture
    default-on, but capture still fails on torch_npu 2.9; add a version gate or
    eager fallback before review. See
    [docs/status-2026-12-06.md](docs/status-2026-12-06.md).
  - Validation: fp32 c1/c2/c4 and bf16 c2 graph-vs-eager texts identical;
    73 passed / 5 skipped on 910B4; after the rebase,
    `test_model_runner.py` 10 passed / 4 skipped. Details and repro:
    [docs/graph-capture-2026-12-05.md](docs/graph-capture-2026-12-05.md).
- Step 0 status comment: https://github.com/sgl-project/sglang-omni/issues/4310#issuecomment-7038594567
- HF/vendor inference bug: https://github.com/sgl-project/sglang-omni/issues/4385
  - Title: `[Bug][Nemotron 3.5 ASR] HF/vendor path emits blank transcripts while the GGUF reference transcribes correctly`
  - Status: **open, fix merged**; root cause is the Transformers torch_npu SDPA
    mask conversion, fixed by [#4445](https://github.com/sgl-project/sglang-omni/pull/4445)
    at `a1af4a2e`. Parity after the fix: 16/16 FLEURS clips, overall 0.196 fp32
    vs the GGUF 0.136. Needs the closing comment and close.
- Related:
  - Roadmap focus: https://github.com/sgl-project/sglang-omni/issues/1081
  - Precedent for NPU model tracking: https://github.com/sgl-project/sglang-omni/issues/2076

## Model

| Item | Value |
|---|---|
| HF repo | `nvidia/nemotron-3.5-asr-streaming-0.6b` |
| Params | 637,997,088 (~0.64B, F32 checkpoint) |
| Architecture | multilingual RNN-T, greedy decoding only |
| Capabilities | offline transcription + native PCM streaming without VAD/manual commit |
| Memory | small; 910B3 64 GB and 5090 32 GB are both ample |

## Existing code to build on

- Model family: `sglang_omni/models/nemotron3_5_asr/`
  - `config.py`: single `asr` stage, `architecture = "Nemotron3_5AsrForRNNT"`
  - `stages.py`: `create_nemotron3_5_asr_executor`
  - `model_runner.py`: `GRAPH_CAPTURE_DEVICE_TYPES = frozenset({"cuda", "xpu"})` on
    `main`; #5013 adds `"npu"` and pins NPU graph runs to `sdpa`
    - until #5013 merges, NPU encoder graph capture is unavailable; eager
      fallback via `--asr.factory.enable_encoder_cuda_graph false`
  - `encoder.py`, `decoder.py`, `streaming.py`, `realtime.py`, `session.py`
- Docs:
  - `docs/cookbook/nemotron3_5_asr.md`
  - `docs/basic_usage/asr.md`
  - `docs/other_platforms/installation_xpu.md` (Nemotron 3.5 ASR, single XPU)
- NPU conventions:
  - `examples/configs/qwen3_tts_1_7b_npu.yaml` (attention_backend: ascend, sampling_backend: pytorch)
  - `sglang_omni/models/higgs_tts/npu_fallback.py` (pure-torch sampling fallbacks)
  - #2076 (Qwen3-ASR NPU: NPUGraph, BF16, A3 reference)

## Plan

### M0 — eager correctness on 910B3
- [x] Pin environment: CANN 9.x, torch_npu version, sglang-omni commit
- [ ] Reproduce the GPU/XPU reference path (offline + `/v1/realtime`) — no GPU in the pod; compare against the recorded XPU/CUDA transcripts
- [x] Run eager on NPU with `--asr.factory.enable_encoder_cuda_graph false`
- [x] Fix op/device/dtype issues (RNN-T decoder, conv encoder, streaming state) — no operator changes needed; PR 1 adds NPU stream synchronization and realtime limits
- [x] Compare BF16 transcripts against GPU on a small multilingual set — resolved through the #4445 fix and the FLEURS graph-vs-eager check; fp32 and bf16 agree on 11/16 clips and graph/eager texts are identical
- [x] Finish server `/v1/realtime` validation on a host with more than the 8 GiB cgroup used in Step 0 — passed on a 64 GiB cgroup

### M1 — performance
- [x] Decide: extend graph capture to NPU — works on torch_npu 2.10 with `sdpa` attention; the 2.9-stack failures were the v1/v2 auxiliary stream (`107025`) and `eager_mask`'s device scalar (`107030`). Track the enablement PR as the remaining step.
- [x] Measure streaming window / latency / throughput at c1 and higher concurrency — `logs/bench_fp32_c124.json`, ~0.07 s per 320 ms window, aggregate RTF 4.1x/7.9x/13.5x at c1/c2/c4
- [x] Record SKU explicitly (910B3/A2 vs #2076's A3 reference) — every number is labelled 910B4 (A2, 32 GB HBM)

### M2 — coverage
- [x] Add/extend unit tests if any are device-sensitive — #4381 added the NPU stream-sync coverage; #5013 adds the graph/sdpa tests
- [ ] Ascend CI coverage if an NPU runner is available — still no NPU runner; `omni-ci-gate` needs a model/stage label on every PR
- [x] PR with results, limitations, and reproduction commands — #4381 and #4445 merged; #5013 open for the graph enablement

## Risks / open questions

- CANN op coverage for RNN-T decoder / conv encoder / streaming state.
- NPU graph capture support (ATB/FIA) and its interaction with streaming buckets.
- The test pod is 910B4 (A2, 32 GB), not the 910B3 target and not the A3 reference used in #2076; maintainers may ask for A3 results.
- NPU toolchain maturity (operator libs / drivers / build), noted in #1597 comments.
- The HF/vendor Nemotron 3.5 inference path used to blank most FLEURS clips (13/16 NPU, 9/16 CPU). That was the Transformers torch_npu SDPA mask conversion, not the model; PR [#4445](https://github.com/sgl-project/sglang-omni/pull/4445) fixes it and parity is back to 0.196 overall fp32. The remaining `de`/`zh` gap is accuracy on a 4-clip sample, not a runtime bug.

## Next actions

1. [done] Claim accepted; #1597 checklist updated with `Nemotron 3.5 ASR (@hereisaway #4310)`.
2. [done] Pin and record the exact CANN / torch_npu / sglang-omni versions.
3. [done] Run the NPU eager path and the in-process streaming path for float32 and bfloat16.
4. [done] Push PR 1 changes and open PR #4381; it is now ready for review at `ae62c57`.
5. [done] Start a pod with more host memory (64 GiB) and finish server `/v1/realtime`.
6. [done] Record commands and reproduction scripts under `docs/step0-report.md` and `scripts/step0/`.
7. [done] Build a NeMo-Speech.cpp GGUF reference; it confirms the HF/vendor path is the parity blocker, not NPU.
8. [done] File the HF/vendor Nemotron 3.5 inference bug upstream: #4385.
9. [done] Add the native realtime lifecycle checks requested in #4310: interleaved sessions, disconnect/reconnect, cancellation during encoding, and slot reuse with different audio. Warm paths pass; cold-compile cancellation leaves a transient `session_open_timeout` documented in the report.
10. [open] Ask @ping1jing2 to confirm whether 910B4 (A2) results are enough or 910B3 validation is needed. Still unanswered after review round 1; raise it with the approval ping.
11. [done] M1: evaluate `NemotronStreamingEncoderGraphRunner` + `NpuDeviceGraphBackend`; capture failed on the 2.9 stack and now succeeds on torch_npu 2.10 with `sdpa` attention ([docs/graph-capture-2026-12-05.md](docs/graph-capture-2026-12-05.md)).
12. [done] M1: measure streaming window latency and throughput at c1 and higher concurrency; record the SKU explicitly (910B4).
13. [done] M2: add/extend device-sensitive tests, Ascend CI coverage if a runner is available, and land PR #4381 with results and limitations. Merged at `4c76a6bc`; 59 passed / 5 skipped on 910B4 plus `test_device.py` 12 passed; no NPU CI runner.
14. [done] Re-run en/de/ja/zh parity after the #4385 fix: 16/16 transcripts on both paths, overall 0.196 fp32 (GGUF 0.136). #4445 merged at `a1af4a2e`.
15. [done] Review round 1 (2026-11-23): answer all four review comments and fix the
    `isort` / `black-jupyter` lint failures. Verification and the reasoning behind
    each change: [docs/review-2026-11-24.md](docs/review-2026-11-24.md).
16. [done] Review round 2 (2026-11-24 to 2026-12-04): scope the session limits to
    NPU, drop the stream-predicate monkeypatch, route SDPA through
    `attention_interface` with `position_bias`, strengthen the regression test,
    and replace the 5.13 `UPSTREAM.md` rule. All fixed and verified locally:
    [docs/review-2026-12-05.md](docs/review-2026-12-05.md).
17. [done] Ask `charliechenye` (#4381) and `Ratish1` (#4445) to re-review the
     2026-12-05 pushes (`1d3a17e`, `78adf6b`). Both PRs merged on 2026-12-06.
18. [open] Close #4385 with the parity comment (link merged #4445 `a1af4a2e`),
    and post the #4381/#4445 merge status plus the #5013 state on #4310.
19. [in progress] Graph-capture follow-up: PR [#5013](https://github.com/sgl-project/sglang-omni/pull/5013)
    is open and rebased onto `main` `a1af4a2e` (head `0a20ab38`, two commits,
    two files +45/−5). It adds `npu` to `GRAPH_CAPTURE_DEVICE_TYPES` and pins
    NPU graph runs to `sdpa`. Fix the `lint` failures and gate the 2.9 stack
    before asking for review. See
    [docs/graph-capture-2026-12-05.md](docs/graph-capture-2026-12-05.md) and
    [docs/status-2026-12-06.md](docs/status-2026-12-06.md).
20. [open] #5013: add `# noqa: leading-underscore` to the four
    `_attn_implementation` sites and an `else: pass` (or restructure) for the
    `if` at `model_runner.py:115`, then push and re-run `lint`.
21. [open] #5013: add a `torch_npu >= 2.10` gate or an eager fallback for NPU
    capture. Without it, adding `npu` to the set makes the default path capture
    on 2.9 and fail startup, which contradicts the PR body.
22. [open] #5013: ask for a `run-asr-ci` (or model/stage) label to clear
    `omni-ci-gate`, and request review from `charliechenye` (merged #4381),
    `ping1jing2` (roadmap owner), and `0xtoward`/`Ratish1` (parity/graph context).
23. [open] Long term: upstream the `position_bias` handling to Transformers so
    the vendored backport can be dropped, and keep pushing for an Ascend CI
    runner so NPU PRs do not depend on manual evidence.
