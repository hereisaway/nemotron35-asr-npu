# NPU graph capture on the new torch_npu stack — 2026-12-05

## Conclusion

Graph capture now works end to end for Nemotron 3.5 ASR on Ascend 910B4.
Both failures recorded in `docs/step0-report.md` are gone after moving to
torch_npu 2.10 and keeping the encoder attention on `sdpa`:

1. `107025` (v1/v2 fusion-attention auxiliary stream) — fixed by the stack:
   torch_npu 2.10's op-plugin routes SDPA to `npu_fusion_attention_v3`, which
   skips the event tail while capturing.
2. `107030` (synchronous host→device copy) — avoided by `sdpa`: Transformers'
   `eager_mask` creates a device scalar inside capture, while `sdpa_mask` does
   not. No need to patch Transformers for this model.

Reproduction scripts: `scripts/graph_capture/`.

## Environment

| Item | Value |
|---|---|
| NPU | 1× Ascend 910B4 (A2), 32 GB HBM (`ASCEND_VISIBLE_DEVICES=6`) |
| CANN | 9.2.1 |
| torch / torch_npu | 2.10.0+cpu / 2.10.0.post7 (Huawei PyPI mirror, aarch64) |
| transformers | 5.19.0 |
| sglang / sglang-omni | 0.5.23 (`--no-deps`) / fork `feat/nemotron35-asr-npu` `1d3a17e` |
| Python | 3.11.18 |
| venv | `/opt/atomgit/venv-npu210` (isolated; `/opt/venv` untouched) |
| model | `/opt/atomgit/models/nemotron-3.5-asr-streaming-0.6b` |

Keep the same compiler serialization as before:
`TBE_PARALLEL_COMPILER=0`, `TBE_OP_PARALLEL_COMPILER=0`,
`MAX_COMPILE_CORE_NUMBER=1`, `TASK_QUEUE_ENABLE=1`, `PER_STREAM_QUEUE=1`,
`ASCEND_LAUNCH_BLOCKING` unset. Also keep CANN's `python/site-packages` and
`opp/.../tbe` in `PYTHONPATH`, otherwise TBE fusion initialization fails with
`No module named 'tbe'`.

## Root-cause chain confirmed on hardware

| Case | Result |
|---|---|
| direct `npu_fusion_attention` (legacy v1/v2, `sync=False`) | **fails**, `AclmdlRICaptureEnd 107025` |
| direct `npu_fusion_attention_v3` | captures, replay vs eager `max_abs_diff = 0.0` |
| `F.scaled_dot_product_attention` (BNSD, fp32, bool mask) | captures, diff `0.0` |
| forced math SDPA | captures, diff `0.0` |
| full encoder, `eager` attention | **fails**, `aclrtMemcpy 107030` |
| full encoder, `sdpa` attention | `CAPTURE_OK` |
| runner (`NemotronStreamingEncoderGraphRunner` + `NpuDeviceGraphBackend`) | `captured: true`, 1.18 s capture, batches `[1, 2, 3, 4]` |

The `107030` traceback points at
`transformers/masking_utils.py:606` in `eager_mask`:
`torch.where(mask, torch.tensor(0.0, device=mask.device, dtype=dtype), min_dtype)`.
Creating that device scalar performs a synchronous H2D copy, which is illegal in
capture. The `sdpa` mask path never creates it, and on this stack SDPA dispatch
lands on the capture-safe v3 op.

For reference, upstream op-plugin commit `bf4aa12229` (GitCode MR !6297, paired
with `Ascend/pytorch` MR !50363, 2026-11-28) unified SDPA dispatch to
`npu_fusion_attention_v3`. The v3 op has
`if (!sync && is_capture == CaptureStatus::None)`; the legacy interface still
has an unconditional `if (!sync)` event tail. Calling the legacy API directly
still fails on 2.10.0.post7, so that Ascend-side defect remains for direct
callers (vllm-omni #9812/#9885, Ascend/op-plugin#8, DeepSpeed #8933).

## Graph vs eager (fp32, `query_to_draw.wav`, 5 windows)

| Concurrency | eager steady windows | graph steady windows | texts |
|---|---|---|---|
| c1 | ~0.07 s | ~0.025–0.030 s | identical |
| c2 | 0.081–0.095 s | 0.026–0.037 s | identical (`texts_match: true`) |
| c4 | 0.086–0.102 s | 0.028–0.039 s | identical (`texts_match: true`) |

First window: eager pays ~5.2 s of TBE compile for a new batch shape; graph
pays ~0.08 s because capture/compile happened before streaming.
Captured buckets are `[1, 2, 3, 4]` for `--max-batch-size 4`.
The transcript was `What is happening in this video` on every stream, which
requires the #4445 parity fix; without it the vendored attention blanks the
audio. For this experiment the fix was backported on a separate validation
branch (see below).

## Validation of the enablement patch

- fp32, c2/c4: graph/eager texts identical (see table above).
- **bf16, c2, `query_to_draw.wav`**: eager steady 0.079–0.093 s, graph steady
  0.022–0.032 s, first window 0.084 s vs eager 21.3 s; both streams transcribe
  `What is happening in this video` (`texts_match: true`).
- Unit tests on 910B4: `pytest tests/unit_test/nemotron3_5_asr tests/unit_test/utils/test_device.py`
  → **73 passed, 5 skipped**, including the new host-independent
  `npu in GRAPH_CAPTURE_DEVICE_TYPES` / config-pinning test and the NPU-only
  test asserting captured batches `[1, 2]`.
- A second local clip (`query_to_cars.wav`, 48 kHz) still transcribes empty on
  both eager and graph, so it only confirms graph/eager agreement, not
  multilingual correctness.
- **FLEURS en/de/ja/zh** (first test clip per locale, full audio, parquet bytes
  decoded with soundfile instead of torchcodec): graph and eager produced
  **identical transcripts in all four locales**, each close to the FLEURS
  reference. Steady windows were ~0.08–0.09 s eager vs ~0.022–0.032 s graph.

  | Locale | Duration | Eager / graph text (identical) |
  |---|---|---|
  | en_us | 10.56 s | `However, due to the slow communication channels, styles in the West could lag behind by twenty five to thirty years` |
  | de_de | 17.94 s | `Für die besten Aussichten auf Hongkong sollten Sie die Insel verlassen und zum gegenüberliegenden Ufer von Kovlun` |
  | ja_jp | 10.44 s | `インターネットで敵体的環境コースについて検索するとおそらく現地企業の住所が出てくるでしょう` |
  | cmn_hans_cn | 10.38 s | `这并不是告别, 这是一个偏章的结束, 也是新偏章的开始` |

  Script: `scripts/graph_capture/fleurs_graph_check.py`.

## Code changes

`hereisaway/sglang-omni` branch `feat/nemotron35-asr-npu-graph`, commits
`a4b6e27` and `e7bbe0f` (based on #4381's `1d3a17e`):

- add `npu` to `GRAPH_CAPTURE_DEVICE_TYPES` in
  `sglang_omni/models/nemotron3_5_asr/model_runner.py`;
- when graph capture is requested on NPU, pin `config._attn_implementation` and
  `config.encoder_config._attn_implementation` to `sdpa`, with a comment
  explaining both the v3 dispatch and the `eager_mask` H2D copy;
- update `tests/unit_test/nemotron3_5_asr/test_model_runner.py`: the NPU case now
  expects graph execution, asserts the `sdpa` pin, adds a host-independent
  device-type test and an NPU-only real capture test.

Validation-only branch `validation/nemotron-parity-backport` carries the
equivalent of #4445's `position_bias` change so that the transcript can be used
as a correctness check on this checkout. It is not part of the graph PR and
should be dropped once #4445 lands.

## PR status

Draft PR [#5013](https://github.com/sgl-project/sglang-omni/pull/5013) was
opened on 2026-12-06 against `sgl-project/sglang-omni@main`, head
`hereisaway:feat/nemotron35-asr-npu-graph`. It is a draft because it is stacked
on #4381; the diff shows 5 commits from that ancestry, and only the last two
(`a4b6e27` enablement, `e7bbe0f` tests) belong to this work. The PR body states
explicitly that it is **not** a fix for #4385 (fixed by #4445) or for the
generic NPUGraph stream issue (Ascend/pytorch#199, Ascend/op-plugin#8).

## Next steps

1. Draft PR [#5013](https://github.com/sgl-project/sglang-omni/pull/5013) is open
   and stacked on #4381. After #4381 and #4445 land, rebase the branch onto
   main and drop the local parity backport.
2. Add a unit test asserting `npu` is in `GRAPH_CAPTURE_DEVICE_TYPES` and that
   the runner forces `sdpa` on NPU (host-independent), plus an NPU-only test
   capturing batches 1..4.
3. Repeat the comparison in bf16 and with longer/multilingual audio; verify
   graph replay against eager on more than one transcript.
4. If the legacy `npu_fusion_attention` API must be used by other Ascend
   callers, file a GitCode `Ascend/op-plugin` issue with the minimal repro in
   `scripts/graph_capture/sdpa_capture_probe.py` (case `sdpa_v12`) asking for
   the v3 capture guard to be backported to v1/v2.
5. Keep the review pings on #4381 / #4445 moving; those are independent of
   this graph work.
