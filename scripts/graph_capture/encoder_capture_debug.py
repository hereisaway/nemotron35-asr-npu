"""Capture the full encoder with eager attention and print the full error/traceback.

Usage:
  PYTHONPATH=/opt/atomgit/sglang-omni NEMOTRON_MODEL_PATH=... \
    python encoder_capture_debug.py --target encoder --attn-impl eager
"""

from __future__ import annotations

import argparse
import os
import traceback

os.environ.setdefault("PER_STREAM_QUEUE", "1")
os.environ.setdefault("TASK_QUEUE_ENABLE", "1")
os.environ.pop("ASCEND_LAUNCH_BLOCKING", None)

import torch  # noqa: E402
import torch_npu  # noqa: E402

from sglang_omni.vendor.nemotron3_5_asr.configuration_nemotron3_5_asr import (  # noqa: E402
    Nemotron3_5AsrConfig,
)
from sglang_omni.vendor.nemotron3_5_asr.modeling_nemotron3_5_asr import (  # noqa: E402
    Nemotron3_5AsrForRNNT,
)

MODEL = os.environ["NEMOTRON_MODEL_PATH"]
DEVICE = torch.device("npu")


def build(model, name: str):
    encoder_config = model.config.encoder_config
    mel_bins = int(encoder_config.num_mel_bins)
    hidden = int(encoder_config.hidden_size)
    features = torch.randn(1, 25, mel_bins, device=DEVICE)
    if name == "encoder":
        return lambda: model.encoder(features, attention_mask=None, use_cache=False)
    if name == "block":
        hidden_states = torch.randn(1, 8, hidden, device=DEVICE)
        positions = model.encoder.encode_positions(hidden_states, cached_frames=0)
        layer = model.encoder.layers[0]
        return lambda: layer(
            hidden_states,
            attention_mask=None,
            all_masked_rows=None,
            position_embeddings=positions,
            past_key_values=None,
            padding_cache=None,
            use_cache=False,
        )
    if name == "attn":
        hidden_states = torch.randn(1, 8, hidden, device=DEVICE)
        positions = model.encoder.encode_positions(hidden_states, cached_frames=0)
        return lambda: model.encoder.layers[0].self_attn(
            hidden_states, position_embeddings=positions
        )
    raise SystemExit(f"unknown target {name}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", default="encoder")
    parser.add_argument("--attn-impl", default="eager")
    args = parser.parse_args()
    torch.npu.set_device(DEVICE)
    torch.npu.config.allow_internal_format = False
    config = Nemotron3_5AsrConfig.from_pretrained(MODEL, local_files_only=True)
    config._attn_implementation = args.attn_impl
    config.encoder_config._attn_implementation = args.attn_impl
    model = Nemotron3_5AsrForRNNT.from_pretrained(
        MODEL, config=config, dtype=torch.float32, local_files_only=True
    ).to(DEVICE)
    model.eval()
    build_fn = build(model, args.target)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    try:
        with torch.npu.graph(graph):
            build_fn()
        torch.npu.synchronize()
        print("CAPTURE_OK", args.target, args.attn_impl)
    except Exception:
        traceback.print_exc()


if __name__ == "__main__":
    main()
