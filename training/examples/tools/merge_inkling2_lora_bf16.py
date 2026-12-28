#!/usr/bin/env python3
"""Standalone one-shot BF16 merge script for Inkling2 original base + shared_outer_v1 LoRA.

Zero internal dependencies: uses only Python stdlib, PyTorch, and safetensors.
Dequantizes the original Inkling2 NVFP4 / MXFP8 packed experts (w13_weight, w2_weight)
and merges a pure shared_outer_v1 LoRA (attention/head + w1/w3 shared A, w2 shared B)
in FP32, casting directly to BF16 (standard RTN, no stochastic rounding).

Usage:
    python3 merge_inkling2_lora_bf16.py \
        --base-dir /path/to/inkling_base \
        --adapter-dir /path/to/lora_adapter \
        --output-dir /path/to/merged_bf16 \
        --device cuda
"""

from __future__ import annotations

import argparse
import contextlib
import json
import re
import shutil
import sys
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file

_E2M1_LUT = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)

_ATTN_RE = re.compile(r"^layers\.(\d+)\.attn\.([A-Za-z0-9_]+)\.lora_([AB])\.weight$")
_HEAD_RE = re.compile(r"^(?:lm_head|unembed)\.lora_([AB])\.weight$")
_EXPERT_RE = re.compile(r"^layers\.(\d+)\.(?:moe|mlp)\.experts\.(w[123])\.lora_([AB])\.weight$")

_BASE_W13_RE = re.compile(r"^(?:model\.llm\.)?layers\.(\d+)\.mlp\.experts\.w13_weight$")
_BASE_W2_RE = re.compile(r"^(?:model\.llm\.)?layers\.(\d+)\.mlp\.experts\.w2_weight$")
_BASE_ATTN_RE = re.compile(r"^(?:model\.llm\.)?layers\.(\d+)\.attn\.([A-Za-z0-9_]+)\.weight$")
_BASE_HEAD_RE = re.compile(r"^(?:model\.llm\.)?(?:unembed|lm_head)\.weight$")
_SIDECAR_SUFFIXES = ("_weight_scale", "_weight_amax", "_weight_outer_scale_denominator")


def _canonical_key(key: str) -> str:
    name = key
    for prefix in ("base_model.model.", "model."):
        while name.startswith(prefix):
            name = name[len(prefix) :]
    for prefix in ("llm.", "language_model."):
        if name.startswith(prefix):
            name = name[len(prefix) :]
    return re.sub(r"\.lora_([AB])\.[^.]+\.weight$", r".lora_\1.weight", name)


def _load_adapter_tensors(adapter_dir: Path) -> dict[str, torch.Tensor]:
    index_path = adapter_dir / "adapter_model.safetensors.index.json"
    single_path = adapter_dir / "adapter_model.safetensors"
    tensors: dict[str, torch.Tensor] = {}
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text())["weight_map"]
        by_shard: dict[str, list[str]] = {}
        for k, shard in weight_map.items():
            by_shard.setdefault(shard, []).append(k)
        for shard, keys in by_shard.items():
            with safe_open(str(adapter_dir / shard), framework="pt", device="cpu") as f:
                for k in keys:
                    tensors[k] = f.get_tensor(k)
    elif single_path.is_file():
        with safe_open(str(single_path), framework="pt", device="cpu") as f:
            for k in f.keys():
                tensors[k] = f.get_tensor(k)
    else:
        raise FileNotFoundError(f"Expected {single_path} or {index_path}")
    return tensors


def _parse_adapter(adapter_dir: Path) -> tuple[float, dict[str, Any]]:
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
    if cfg.get("use_dora", False):
        raise ValueError("Only plain LoRA is supported (use_dora=True is not supported)")
    r = int(cfg["r"])
    alpha = float(cfg["lora_alpha"])
    if r <= 0:
        raise ValueError(f"Invalid LoRA rank r={r}")
    scaling = alpha / r

    raw = _load_adapter_tensors(adapter_dir)
    if not raw:
        raise ValueError(f"Empty adapter in {adapter_dir}")

    attn: dict[tuple[int, str], dict[str, torch.Tensor]] = {}
    head: dict[str, torch.Tensor] = {}
    experts: dict[tuple[int, str], dict[str, torch.Tensor]] = {}

    for orig_key, tensor in raw.items():
        name = _canonical_key(orig_key)
        if m := _ATTN_RE.fullmatch(name):
            slot = attn.setdefault((int(m[1]), m[2]), {})
            if m[3] in slot:
                raise ValueError(f"Duplicate adapter key: {orig_key}")
            slot[m[3]] = tensor
        elif m := _HEAD_RE.fullmatch(name):
            if m[1] in head:
                raise ValueError(f"Duplicate head adapter key: {orig_key}")
            head[m[1]] = tensor
        elif m := _EXPERT_RE.fullmatch(name):
            layer, wname, ab = int(m[1]), m[2], m[3]
            is_shared = (wname in ("w1", "w3") and ab == "A") or (wname == "w2" and ab == "B")
            if is_shared and tensor.ndim == 3:
                if tensor.shape[0] != 1:
                    raise ValueError(f"Shared factor {orig_key} must have dim0=1, got {tuple(tensor.shape)}")
                tensor = tensor.squeeze(0)
            if is_shared and tensor.ndim != 2:
                raise ValueError(f"Shared factor {orig_key} must be 2D, got {tuple(tensor.shape)}")
            if not is_shared and tensor.ndim != 3:
                raise ValueError(f"Per-expert factor {orig_key} must be 3D, got {tuple(tensor.shape)}")
            slot = experts.setdefault((layer, wname), {})
            if ab in slot:
                raise ValueError(f"Duplicate expert adapter key: {orig_key}")
            slot[ab] = tensor
        else:
            raise ValueError(f"Unsupported adapter key (expected shared_outer_v1 LoRA): {orig_key}")

    for key_id, pair in attn.items():
        if set(pair) != {"A", "B"}:
            raise ValueError(f"Incomplete attention LoRA pair {key_id}: {sorted(pair)}")
    for key_id, pair in experts.items():
        if set(pair) != {"A", "B"}:
            raise ValueError(f"Incomplete expert LoRA pair {key_id}: {sorted(pair)}")
    if head and set(head) != {"A", "B"}:
        raise ValueError(f"Incomplete head LoRA pair: {sorted(head)}")

    return scaling, {"r": r, "attn": attn, "head": head, "experts": experts}


def _orient_to_peft(t: torch.Tensor, *, which: str, out_f: int, in_f: int, rank: int, label: str) -> torch.Tensor:
    """Orient 2D or 3D factor to PEFT layout: A [..., r, in_f], B [..., out_f, r]."""
    peft = (rank, in_f) if which == "A" else (out_f, rank)
    trainer = (peft[1], peft[0])
    tail = tuple(t.shape[-2:])
    if peft == trainer:
        raise ValueError(f"{label} orientation ambiguous: rank={rank} equals dim={peft[0]}")
    if tail == peft:
        return t
    if tail == trainer:
        return t.transpose(-2, -1)
    raise ValueError(f"{label} has shape {tuple(t.shape)}; expected PEFT {peft} or trainer {trainer}")


def _dequant_nvfp4_one(
    packed_e: torch.Tensor,
    scale_e: torch.Tensor,
    amax_e: torch.Tensor,
    denom_e: torch.Tensor,
    lut: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    p = packed_e.to(device)
    N, K2 = p.shape
    vals = torch.stack((lut[(p & 0x0F).long()], lut[(p >> 4).long()]), dim=-1).view(N, (K2 * 2) // 16, 16)
    s = scale_e.to(device=device, dtype=torch.float32).unsqueeze(-1)
    alpha = amax_e.to(device=device, dtype=torch.float32) / denom_e.to(device=device, dtype=torch.float32)
    return (vals * s * alpha).view(N, K2 * 2)


def _dequant_mxfp8_one(values_e: torch.Tensor, scale_e: torch.Tensor, device: torch.device) -> torch.Tensor:
    v = values_e.to(device=device, dtype=torch.float32)
    N, K = v.shape
    sc = torch.exp2(scale_e.view(torch.uint8).to(device=device, dtype=torch.float32) - 127.0).clamp(min=2.0**-127)
    return (v.view(N, K // 32, 32) * sc.unsqueeze(-1)).view(N, K)


class _QuantExpertSource:
    """Streams one expert [N, K] in FP32 from original NVFP4 (uint8) or MXFP8 (E4M3) base tensors."""

    def __init__(
        self,
        key: str,
        tensor: torch.Tensor,
        base_dir: Path,
        weight_map: dict[str, str],
        handles: dict[str, Any],
        stack: contextlib.ExitStack,
        device: torch.device,
    ) -> None:
        self.tensor = tensor
        self.device = device

        def _get(sidecar: str) -> torch.Tensor:
            shard = weight_map.get(sidecar)
            if shard is None:
                raise KeyError(f"Missing quantized sidecar {sidecar} for {key}")
            if shard not in handles:
                handles[shard] = stack.enter_context(safe_open(str(base_dir / shard), framework="pt", device="cpu"))
            return handles[shard].get_tensor(sidecar)

        if tensor.dtype == torch.uint8:
            self.kind = "nvfp4"
            self.scale = _get(f"{key}_scale")
            self.amax = _get(f"{key}_amax").reshape(-1)
            self.denom = _get(f"{key}_outer_scale_denominator").reshape(-1)
            self.lut = torch.tensor(_E2M1_LUT, dtype=torch.float32, device=device)
            self.shape = (tensor.shape[0], tensor.shape[1], tensor.shape[2] * 2)
        elif tensor.dtype == torch.float8_e4m3fn:
            self.kind = "mxfp8"
            self.scale = _get(f"{key}_scale")
            self.amax = self.denom = self.lut = None
            self.shape = tuple(tensor.shape)
        else:
            raise ValueError(f"Expected NVFP4 (uint8) or MXFP8 (float8_e4m3fn) expert weight for {key}, got {tensor.dtype}")

    def expert_fp32(self, e: int) -> torch.Tensor:
        if self.kind == "nvfp4":
            assert self.amax is not None and self.denom is not None and self.lut is not None
            dn = self.denom[e] if self.denom.numel() > 1 else self.denom[0]
            return _dequant_nvfp4_one(self.tensor[e], self.scale[e], self.amax[e], dn, self.lut, self.device)
        return _dequant_mxfp8_one(self.tensor[e], self.scale[e], self.device)


def _merge_dense_bf16(
    base_w: torch.Tensor, pair: dict[str, torch.Tensor], scaling: float, rank: int, device: torch.device, label: str
) -> tuple[torch.Tensor, float]:
    out_f, in_f = base_w.shape
    a = _orient_to_peft(pair["A"], which="A", out_f=out_f, in_f=in_f, rank=rank, label=f"{label} lora_A")
    b = _orient_to_peft(pair["B"], which="B", out_f=out_f, in_f=in_f, rank=rank, label=f"{label} lora_B")
    delta = float(scaling) * (b.to(device=device, dtype=torch.float32) @ a.to(device=device, dtype=torch.float32))
    merged = base_w.to(device=device, dtype=torch.float32) + delta
    if not torch.isfinite(merged).all():
        raise ValueError(f"Non-finite value produced while merging {label}")
    return merged.to(torch.bfloat16).cpu(), float(delta.abs().max().item())


def _merge_w13_bf16(
    src: _QuantExpertSource,
    p1: dict[str, torch.Tensor] | None,
    p3: dict[str, torch.Tensor] | None,
    scaling: float,
    rank: int,
    device: torch.device,
    layer: int,
) -> tuple[torch.Tensor, float]:
    E, two_inter, hidden = src.shape
    if two_inter % 2 != 0:
        raise ValueError(f"layer {layer} w13 has odd row count {two_inter}")
    inter = two_inter // 2

    def _prep(pair: dict[str, torch.Tensor] | None, wn: str):
        if pair is None:
            return None, None
        if pair["B"].shape[0] != E:
            raise ValueError(f"layer {layer} {wn} lora_B has {pair['B'].shape[0]} experts, expected {E}")
        a = _orient_to_peft(pair["A"], which="A", out_f=inter, in_f=hidden, rank=rank, label=f"L{layer}.{wn}.A")
        b = _orient_to_peft(pair["B"], which="B", out_f=inter, in_f=hidden, rank=rank, label=f"L{layer}.{wn}.B")
        return a.to(device=device, dtype=torch.float32), b.to(device=device, dtype=torch.float32)

    a1, b1 = _prep(p1, "w1")
    a3, b3 = _prep(p3, "w3")
    out = torch.empty((E, two_inter, hidden), dtype=torch.bfloat16, device="cpu")
    max_delta = 0.0
    for e in range(E):
        w_e = src.expert_fp32(e)
        # Original w13 interleaves gate (w1, even rows) and up (w3, odd rows).
        if a1 is not None and b1 is not None:
            d1 = float(scaling) * (b1[e] @ a1)
            w_e[0::2, :] = w_e[0::2, :] + d1
            max_delta = max(max_delta, float(d1.abs().max().item()))
        if a3 is not None and b3 is not None:
            d3 = float(scaling) * (b3[e] @ a3)
            w_e[1::2, :] = w_e[1::2, :] + d3
            max_delta = max(max_delta, float(d3.abs().max().item()))
        if not torch.isfinite(w_e).all():
            raise ValueError(f"Non-finite value produced at layer {layer} w13 expert {e}")
        out[e] = w_e.to(torch.bfloat16).cpu()
    return out, max_delta


def _merge_w2_bf16(
    src: _QuantExpertSource,
    p2: dict[str, torch.Tensor] | None,
    scaling: float,
    rank: int,
    device: torch.device,
    layer: int,
) -> tuple[torch.Tensor, float]:
    E, hidden, inter = src.shape
    a2 = b2 = None
    if p2 is not None:
        if p2["A"].shape[0] != E:
            raise ValueError(f"layer {layer} w2 lora_A has {p2['A'].shape[0]} experts, expected {E}")
        a2 = _orient_to_peft(p2["A"], which="A", out_f=hidden, in_f=inter, rank=rank, label=f"L{layer}.w2.A").to(
            device=device, dtype=torch.float32
        )
        b2 = _orient_to_peft(p2["B"], which="B", out_f=hidden, in_f=inter, rank=rank, label=f"L{layer}.w2.B").to(
            device=device, dtype=torch.float32
        )
    out = torch.empty((E, hidden, inter), dtype=torch.bfloat16, device="cpu")
    max_delta = 0.0
    for e in range(E):
        w_e = src.expert_fp32(e)
        if a2 is not None and b2 is not None:
            d2 = float(scaling) * (b2 @ a2[e])
            w_e = w_e + d2
            max_delta = max(max_delta, float(d2.abs().max().item()))
        if not torch.isfinite(w_e).all():
            raise ValueError(f"Non-finite value produced at layer {layer} w2 expert {e}")
        out[e] = w_e.to(torch.bfloat16).cpu()
    return out, max_delta


def _copy_assets_as_bf16(base_dir: Path, output_dir: Path) -> None:
    skip = {"model.safetensors", "model.safetensors.index.json", "hf_quant_config.json"}
    for item in base_dir.iterdir():
        name = item.name
        if name in skip or name.startswith("adapter_") or re.fullmatch(r"model-\d+-of-\d+\.safetensors", name):
            continue
        dst = output_dir / name
        if item.is_dir():
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(item, dst)
        else:
            shutil.copy2(item, dst)

    cfg_path = output_dir / "config.json"
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text())
        changed = False
        if "quantization_config" in cfg:
            cfg.pop("quantization_config", None)
            changed = True
        if isinstance(cfg.get("text_config"), dict) and "quantization_config" in cfg["text_config"]:
            cfg["text_config"].pop("quantization_config", None)
            changed = True
        if changed:
            cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")


def merge_checkpoint(base_dir: Path, adapter_dir: Path, output_dir: Path, device: torch.device) -> dict[str, Any]:
    scaling, parsed = _parse_adapter(adapter_dir)
    rank = parsed["r"]
    output_dir.mkdir(parents=True, exist_ok=True)

    index_path = base_dir / "model.safetensors.index.json"
    single_path = base_dir / "model.safetensors"
    sharded = index_path.is_file()
    if sharded:
        weight_map: dict[str, str] = json.loads(index_path.read_text())["weight_map"]
        shards = list(dict.fromkeys(weight_map.values()))
    elif single_path.is_file():
        with safe_open(str(single_path), framework="pt", device="cpu") as f:
            weight_map = {k: "model.safetensors" for k in f.keys()}
        shards = ["model.safetensors"]
    else:
        raise FileNotFoundError(f"Base checkpoint not found in {base_dir}")

    sidecar_keys = {
        ek.removesuffix("_weight") + suf
        for ek in weight_map
        if _BASE_W13_RE.fullmatch(ek) or _BASE_W2_RE.fullmatch(ek)
        for suf in _SIDECAR_SUFFIXES
    } & set(weight_map)

    consumed_attn: set[tuple[int, str]] = set()
    consumed_experts: set[tuple[int, str]] = set()
    consumed_head = False
    stats = {
        "scaling": scaling,
        "attn_merged": 0,
        "head_merged": 0,
        "expert_w13_dequant_merged": 0,
        "expert_w2_dequant_merged": 0,
        "max_abs_delta": 0.0,
    }
    new_weight_map: dict[str, str] = {}
    total_bytes = 0

    for idx, shard_name in enumerate(shards, 1):
        shard_keys = [k for k, s in weight_map.items() if s == shard_name]
        out_tensors: dict[str, torch.Tensor] = {}
        handles: dict[str, Any] = {}
        with contextlib.ExitStack() as stack:
            handle = stack.enter_context(safe_open(str(base_dir / shard_name), framework="pt", device="cpu"))
            handles[shard_name] = handle
            for key in shard_keys:
                if key in sidecar_keys:
                    continue
                tensor = handle.get_tensor(key)

                if m := _BASE_ATTN_RE.fullmatch(key):
                    layer, proj = int(m[1]), m[2]
                    pair = parsed["attn"].get((layer, proj))
                    if pair is not None:
                        tensor, dmax = _merge_dense_bf16(tensor, pair, scaling, rank, device, f"L{layer}.attn.{proj}")
                        consumed_attn.add((layer, proj))
                        stats["attn_merged"] += 1
                        stats["max_abs_delta"] = max(stats["max_abs_delta"], dmax)

                elif _BASE_HEAD_RE.fullmatch(key) and parsed["head"]:
                    tensor, dmax = _merge_dense_bf16(tensor, parsed["head"], scaling, rank, device, key)
                    consumed_head = True
                    stats["head_merged"] += 1
                    stats["max_abs_delta"] = max(stats["max_abs_delta"], dmax)

                elif m := _BASE_W13_RE.fullmatch(key):
                    layer = int(m[1])
                    src = _QuantExpertSource(key, tensor, base_dir, weight_map, handles, stack, device)
                    p1 = parsed["experts"].get((layer, "w1"))
                    p3 = parsed["experts"].get((layer, "w3"))
                    if p1 is not None:
                        consumed_experts.add((layer, "w1"))
                    if p3 is not None:
                        consumed_experts.add((layer, "w3"))
                    tensor, dmax = _merge_w13_bf16(src, p1, p3, scaling, rank, device, layer)
                    stats["expert_w13_dequant_merged"] += 1
                    stats["max_abs_delta"] = max(stats["max_abs_delta"], dmax)

                elif m := _BASE_W2_RE.fullmatch(key):
                    layer = int(m[1])
                    src = _QuantExpertSource(key, tensor, base_dir, weight_map, handles, stack, device)
                    p2 = parsed["experts"].get((layer, "w2"))
                    if p2 is not None:
                        consumed_experts.add((layer, "w2"))
                    tensor, dmax = _merge_w2_bf16(src, p2, scaling, rank, device, layer)
                    stats["expert_w2_dequant_merged"] += 1
                    stats["max_abs_delta"] = max(stats["max_abs_delta"], dmax)

                out_tensors[key] = tensor.contiguous()
                new_weight_map[key] = shard_name
                total_bytes += tensor.numel() * tensor.element_size()

        save_file(out_tensors, str(output_dir / shard_name))
        print(f"[{idx}/{len(shards)}] Wrote {shard_name} ({len(out_tensors)} tensors)", flush=True)

    unused_attn = set(parsed["attn"]) - consumed_attn
    unused_exp = set(parsed["experts"]) - consumed_experts
    unused_head = bool(parsed["head"]) and not consumed_head
    if unused_attn or unused_exp or unused_head:
        raise RuntimeError(
            f"Unmatched adapter tensors: attn={sorted(unused_attn)}, experts={sorted(unused_exp)}, head={unused_head}"
        )

    if sharded:
        (output_dir / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {"total_size": total_bytes}, "weight_map": new_weight_map}, indent=2) + "\n"
        )

    _copy_assets_as_bf16(base_dir, output_dir)
    return stats


def main() -> int:
    parser = argparse.ArgumentParser(description="Merge Inkling2 shared_outer_v1 LoRA into pure BF16 checkpoint.")
    parser.add_argument("--base-dir", required=True, type=Path, help="Original Inkling2 base checkpoint directory")
    parser.add_argument("--adapter-dir", required=True, type=Path, help="shared_outer_v1 LoRA adapter directory")
    parser.add_argument("--output-dir", required=True, type=Path, help="Output directory for merged BF16 checkpoint")
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device for FP32 dequant + merge matmuls (default: cuda if available else cpu)",
    )
    args = parser.parse_args()
    stats = merge_checkpoint(args.base_dir, args.adapter_dir, args.output_dir, torch.device(args.device))
    print("Merge complete:", json.dumps(stats, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
