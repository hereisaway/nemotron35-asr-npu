"""Compare Nemotron 3.5 ASR streaming: NPU graph replay vs eager.

Usage (from the sglang-omni checkout):
  PYTHONPATH=/opt/atomgit/sglang-omni:$PYTHONPATH \
  NEMOTRON_MODEL_PATH=... python graph_vs_eager.py --batch 4 --windows 5
"""

from __future__ import annotations

import argparse
import json
import os
import time

os.environ.setdefault("PER_STREAM_QUEUE", "1")
os.environ.setdefault("TASK_QUEUE_ENABLE", "1")
os.environ.pop("ASCEND_LAUNCH_BLOCKING", None)

import librosa  # noqa: E402
import numpy as np  # noqa: E402
import torch_npu  # noqa: F401,E402

import sglang_omni.models.nemotron3_5_asr.model_runner as model_runner  # noqa: E402


def build_chunks(waveform: np.ndarray, spec: dict) -> list[np.ndarray]:
    first = int(spec["first_samples"])
    step = int(spec["subsequent_samples"])
    chunks = [waveform[:first]]
    offset = first
    while offset < len(waveform):
        chunk = waveform[offset : offset + step]
        if len(chunk) < step:
            chunk = np.pad(chunk, (0, step - len(chunk)))
        chunks.append(chunk)
        offset += step
    return chunks


def run(use_graph: bool, batch: int, windows: int, audio: str, model: str, dtype: str) -> dict:
    if use_graph:
        model_runner.GRAPH_CAPTURE_DEVICE_TYPES = frozenset(
            set(model_runner.GRAPH_CAPTURE_DEVICE_TYPES) | {"npu"}
        )
    runner = model_runner.Nemotron3_5ASRModelRunner(
        model,
        device="npu",
        enable_encoder_cuda_graph=use_graph,
        encoder_graph_max_batch_size=batch,
        dtype=dtype,
        num_lookahead_tokens=3,
    )
    runner.configure_encoder_state_pool(batch)
    waveform, _ = librosa.load(audio, sr=16000)
    chunks = build_chunks(waveform, runner.streaming_chunk_spec)[:windows]
    states = [runner.new_streaming_decode_state() for _ in range(batch)]
    prepared = [
        [runner.prepare_streaming_chunk(c, language="auto", is_first=j == 0) for j, c in enumerate(chunks)]
        for _ in range(batch)
    ]
    report = {"graph": use_graph, "batch": batch, "windows": []}
    for i in range(windows):
        begin = time.perf_counter()
        result = runner.run_streaming_batch(
            states,
            [prepared[s][i] for s in range(batch)],
            requested_languages=["auto"] * batch,
        )
        report["windows"].append(round(time.perf_counter() - begin, 4))
        report["texts"] = result.clean_texts
    if use_graph and runner.encoder_graph_runner is not None:
        report["captured_batches"] = sorted(runner.encoder_graph_runner.captured_batches)
    runner.close()
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--windows", type=int, default=5)
    parser.add_argument("--audio", default="tests/data/query_to_draw.wav")
    parser.add_argument("--model", default=os.environ.get("NEMOTRON_MODEL_PATH"))
    parser.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    args = parser.parse_args()
    eager = run(False, args.batch, args.windows, args.audio, args.model, args.dtype)
    graph = run(True, args.batch, args.windows, args.audio, args.model, args.dtype)
    print(json.dumps({"eager": eager, "graph": graph, "texts_match": eager.get("texts") == graph.get("texts")}, indent=2))


if __name__ == "__main__":
    main()
