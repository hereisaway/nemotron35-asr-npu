"""Graph vs eager streaming check on FLEURS clips, decoding parquet audio directly.

Avoids torchcodec: FLEURS audio bytes are read from the parquet and decoded
with soundfile. Each locale is run in a fresh pair of runners.

Usage (from the sglang-omni checkout):
  PYTHONPATH=/opt/atomgit/sglang-omni:$PYTHONPATH \
  NEMOTRON_MODEL_PATH=... python fleurs_graph_check.py --locales en_us de_de ja_jp cmn_hans_cn
"""

from __future__ import annotations

import argparse
import io
import json
import os
import time

os.environ.setdefault("PER_STREAM_QUEUE", "1")
os.environ.setdefault("TASK_QUEUE_ENABLE", "1")
os.environ.pop("ASCEND_LAUNCH_BLOCKING", None)

import librosa  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import soundfile as sf  # noqa: E402
import torch_npu  # noqa: F401,E402

import sglang_omni.models.nemotron3_5_asr.model_runner as model_runner  # noqa: E402

DATA_DIR = "/opt/atomgit/data/fleurs"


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


def load_clip(locale: str, index: int = 0) -> tuple[np.ndarray, str]:
    path = f"{DATA_DIR}/parquet-data/{locale}/test-00000-of-00001.parquet"
    frame = pd.read_parquet(path)
    row = frame.iloc[index]
    audio = row["audio"]
    payload = audio["bytes"] if isinstance(audio, dict) else audio
    waveform, sample_rate = sf.read(io.BytesIO(payload), dtype="float32")
    if waveform.ndim > 1:
        waveform = waveform.mean(axis=1)
    if sample_rate != 16000:
        waveform = librosa.resample(waveform, orig_sr=sample_rate, target_sr=16000)
    return np.asarray(waveform, dtype=np.float32), str(row["transcription"])


def run_once(waveform: np.ndarray, use_graph: bool, model: str, dtype: str, windows: int) -> dict:
    if use_graph:
        model_runner.GRAPH_CAPTURE_DEVICE_TYPES = frozenset(
            set(model_runner.GRAPH_CAPTURE_DEVICE_TYPES) | {"npu"}
        )
    runner = model_runner.Nemotron3_5ASRModelRunner(
        model,
        device="npu",
        enable_encoder_cuda_graph=use_graph,
        encoder_graph_max_batch_size=1,
        dtype=dtype,
        num_lookahead_tokens=3,
    )
    runner.configure_encoder_state_pool(1)
    chunks = build_chunks(waveform, runner.streaming_chunk_spec)[:windows]
    windows = len(chunks)
    state = runner.new_streaming_decode_state()
    prepared = [
        runner.prepare_streaming_chunk(c, language="auto", is_first=i == 0)
        for i, c in enumerate(chunks)
    ]
    timings: list[float] = []
    text = ""
    for i in range(windows):
        begin = time.perf_counter()
        result = runner.run_streaming_batch(
            [state], [prepared[i]], requested_languages=["auto"]
        )
        timings.append(round(time.perf_counter() - begin, 4))
        text = result.clean_texts[0]
    runner.close()
    return {"graph": use_graph, "text": text, "windows_s": timings}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--locales", nargs="+", default=["en_us", "de_de", "ja_jp", "cmn_hans_cn"])
    parser.add_argument("--windows", type=int, default=5)
    parser.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    parser.add_argument("--model", default=os.environ.get("NEMOTRON_MODEL_PATH"))
    args = parser.parse_args()
    report = {}
    for locale in args.locales:
        waveform, reference = load_clip(locale)
        eager = run_once(waveform, False, args.model, args.dtype, args.windows)
        graph = run_once(waveform, True, args.model, args.dtype, args.windows)
        report[locale] = {
            "reference": reference,
            "duration_s": round(len(waveform) / 16000, 2),
            "eager": eager,
            "graph": graph,
            "texts_match": eager["text"] == graph["text"],
        }
        print(json.dumps(report[locale], ensure_ascii=False), flush=True)
    print(json.dumps({"dtype": args.dtype, "locales": report}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
