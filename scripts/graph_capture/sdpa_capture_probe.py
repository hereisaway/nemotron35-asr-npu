"""Minimal NPUGraph probe for the SDPA / fusion-attention capture issue.

Each case runs in a fresh process: a failed capture poisons the process.

Usage:
  CASE=sdpa_v12|sdpa_v3|sdpa|sdpa_math python sdpa_capture_probe.py
"""

from __future__ import annotations

import json
import os

os.environ.setdefault("PER_STREAM_QUEUE", "1")
os.environ.setdefault("TASK_QUEUE_ENABLE", "1")
os.environ.pop("ASCEND_LAUNCH_BLOCKING", None)

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import torch_npu  # noqa: E402

CASE = os.environ.get("CASE", "sdpa")
DEVICE = torch.device("npu")
torch.npu.set_device(DEVICE)
torch.npu.config.allow_internal_format = False
torch.manual_seed(0)

B, N, S, D = 1, 8, 32, 64
q = torch.randn(B, N, S, D, device=DEVICE, dtype=torch.float32)
k = torch.randn_like(q)
v = torch.randn_like(q)
mask = torch.ones(B, N, S, S, device=DEVICE, dtype=torch.bool)
mask[..., -1] = False


def build():
    if CASE == "sdpa":
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    if CASE == "sdpa_math":
        with torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.MATH]):
            return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    if CASE in ("sdpa_v12", "sdpa_v3"):
        fn = (
            torch_npu.npu_fusion_attention
            if CASE == "sdpa_v12"
            else torch_npu.npu_fusion_attention_v3
        )
        return fn(
            q,
            k,
            v,
            head_num=N,
            input_layout="BNSD",
            atten_mask=mask,
            scale=1.0 / (D**0.5),
            keep_prob=1.0,
            pre_tockens=S,
            next_tockens=S,
            sparse_mode=0,
            gen_mask_parallel=False,
            sync=False,
        )[0]
    raise SystemExit(f"unknown CASE {CASE}")


def main() -> None:
    with torch.inference_mode():
        expected = build().clone()
        for _ in range(3):
            build()
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        result = {"case": CASE, "torch": torch.__version__, "torch_npu": torch_npu.__version__}
        try:
            with torch.npu.graph(graph):
                actual = build()
            torch.npu.synchronize()
            graph.replay()
            torch.npu.synchronize()
            result["captured"] = True
            result["max_abs_diff"] = (actual.float() - expected.float()).abs().max().item()
        except Exception as error:  # noqa: BLE001
            result["captured"] = False
            result["error"] = str(error).splitlines()[0][:500]
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
