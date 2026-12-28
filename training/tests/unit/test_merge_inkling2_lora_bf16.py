"""Unit tests for the standalone Inkling2 shared_outer_v1 BF16 merge script."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
import torch

safetensors = pytest.importorskip("safetensors")
safe_open = safetensors.safe_open
save_file = pytest.importorskip("safetensors.torch").save_file

_SCRIPT = Path(__file__).resolve().parents[2] / "examples" / "tools" / "merge_inkling2_lora_bf16.py"
_SPEC = importlib.util.spec_from_file_location("merge_inkling2_lora_bf16", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)

_LUT = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])
_E, _H, _I, _R, _SCALING = 4, 128, 64, 8, 2.0
_ATTN = {"wq_du": (64, _H), "wk_dv": (32, _H), "wv_dv": (32, _H), "wo_ud": (_H, 64)}


def _ref_nvfp4(p: torch.Tensor, s: torch.Tensor, am: torch.Tensor, dn: torch.Tensor) -> torch.Tensor:
    vals = torch.stack((_LUT[(p & 15).long()], _LUT[(p >> 4).long()]), dim=-1).view(_E, p.shape[1], -1, 16)
    alpha = am.float().view(_E, 1, 1, 1) / dn.float().view(-1, 1, 1, 1)
    return (vals * s.float().unsqueeze(-1) * alpha).view(_E, p.shape[1], p.shape[2] * 2)


def _ref_mxfp8(v: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    sc = torch.exp2(s.view(torch.uint8).float() - 127.0).clamp(min=2.0**-127).unsqueeze(-1)
    return (v.float().view(_E, v.shape[1], -1, 32) * sc).view(v.shape)


def _read_sharded(directory: Path) -> dict[str, torch.Tensor]:
    idx = json.loads((directory / "model.safetensors.index.json").read_text())
    out: dict[str, torch.Tensor] = {}
    for shard in set(idx["weight_map"].values()):
        with safe_open(str(directory / shard), framework="pt", device="cpu") as f:
            for k in f.keys():
                out[k] = f.get_tensor(k)
    return out


def test_merge_original_nvfp4_and_mxfp8_base_to_pure_bf16(tmp_path: Path) -> None:
    bdir, adir_tr, adir_pf, out_tr, out_pf = (tmp_path / n for n in ("base", "ad_tr", "ad_pf", "out_tr", "out_pf"))
    bdir.mkdir()
    adir_tr.mkdir()
    adir_pf.mkdir()
    g = torch.Generator().manual_seed(0)

    sh0 = {
        "model.llm.layers.0.mlp.experts.w13_weight": torch.randint(0, 256, (_E, 2 * _I, _H // 2), generator=g, dtype=torch.uint8),
        "model.llm.layers.0.mlp.experts.w13_weight_scale": (torch.rand(_E, 2 * _I, _H // 16, generator=g) + 0.5).to(torch.float8_e4m3fn),
        "model.llm.layers.0.mlp.experts.w2_weight": torch.randint(0, 256, (_E, _H, _I // 2), generator=g, dtype=torch.uint8),
        "model.llm.layers.0.mlp.experts.w2_weight_scale": (torch.rand(_E, _H, _I // 16, generator=g) + 0.5).to(torch.float8_e4m3fn),
        "model.llm.layers.0.mlp.experts.w2_weight_amax": torch.rand(_E, generator=g) * 0.1 + 0.05,
        "model.llm.layers.0.mlp.experts.w2_weight_outer_scale_denominator": torch.tensor([2688.0]),
    }
    sh1 = {
        # Cross-shard sidecars for layer 0 w13
        "model.llm.layers.0.mlp.experts.w13_weight_amax": torch.rand(_E, generator=g) * 0.1 + 0.05,
        "model.llm.layers.0.mlp.experts.w13_weight_outer_scale_denominator": torch.tensor([2688.0]),
        "model.llm.layers.1.mlp.experts.w13_weight": (torch.randn(_E, 2 * _I, _H, generator=g) * 16).clamp(-448, 448).to(torch.float8_e4m3fn),
        "model.llm.layers.1.mlp.experts.w13_weight_scale": torch.randint(118, 123, (_E, 2 * _I, _H // 32), generator=g, dtype=torch.uint8),
        "model.llm.layers.1.mlp.experts.w2_weight": (torch.randn(_E, _H, _I, generator=g) * 16).clamp(-448, 448).to(torch.float8_e4m3fn),
        "model.llm.layers.1.mlp.experts.w2_weight_scale": torch.randint(118, 123, (_E, _H, _I // 32), generator=g, dtype=torch.uint8),
    }
    for layer, sh in ((0, sh0), (1, sh1)):
        for nm, shp in _ATTN.items():
            sh[f"model.llm.layers.{layer}.attn.{nm}.weight"] = (torch.randn(shp, generator=g) * 0.05).bfloat16()
    save_file(sh0, str(bdir / "model-00001-of-00002.safetensors"))
    save_file(sh1, str(bdir / "model-00002-of-00002.safetensors"))
    wm = {k: "model-00001-of-00002.safetensors" for k in sh0} | {k: "model-00002-of-00002.safetensors" for k in sh1}
    (bdir / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": 0}, "weight_map": wm}))
    (bdir / "hf_quant_config.json").write_text("{}")
    (bdir / "config.json").write_text(json.dumps({"model_type": "inkling2", "text_config": {"quantization_config": {"k": 1}}}))

    ad_tr, ad_pf = {}, {}
    for layer in (0, 1):
        for nm, (of, inf) in _ATTN.items():
            a = (torch.randn(_R, inf, generator=g) * 0.05).bfloat16()
            b = (torch.randn(of, _R, generator=g) * 0.05).bfloat16()
            ad_tr[f"base_model.model.model.llm.layers.{layer}.attn.{nm}.lora_A.weight"] = a
            ad_tr[f"base_model.model.model.llm.layers.{layer}.attn.{nm}.lora_B.weight"] = b
            ad_pf[f"base_model.model.model.llm.layers.{layer}.attn.{nm}.lora_A.weight"] = a
            ad_pf[f"base_model.model.model.llm.layers.{layer}.attn.{nm}.lora_B.weight"] = b
        for w in ("w1", "w3"):
            a = (torch.randn(_H, _R, generator=g) * 0.05).bfloat16()
            b = (torch.randn(_E, _R, _I, generator=g) * 0.05).bfloat16()
            ad_tr[f"base_model.model.layers.{layer}.moe.experts.{w}.lora_A.weight"] = a
            ad_tr[f"base_model.model.layers.{layer}.moe.experts.{w}.lora_B.weight"] = b
            ad_pf[f"base_model.model.language_model.layers.{layer}.mlp.experts.{w}.lora_A.weight"] = a.T.unsqueeze(0).contiguous()
            ad_pf[f"base_model.model.language_model.layers.{layer}.mlp.experts.{w}.lora_B.weight"] = b.transpose(-2, -1).contiguous()
        a2 = (torch.randn(_E, _I, _R, generator=g) * 0.05).bfloat16()
        b2 = (torch.randn(_R, _H, generator=g) * 0.05).bfloat16()
        ad_tr[f"base_model.model.layers.{layer}.moe.experts.w2.lora_A.weight"] = a2
        ad_tr[f"base_model.model.layers.{layer}.moe.experts.w2.lora_B.weight"] = b2
        ad_pf[f"base_model.model.language_model.layers.{layer}.mlp.experts.w2.lora_A.weight"] = a2.transpose(-2, -1).contiguous()
        ad_pf[f"base_model.model.language_model.layers.{layer}.mlp.experts.w2.lora_B.weight"] = b2.T.unsqueeze(0).contiguous()
    for d, tensors in ((adir_tr, ad_tr), (adir_pf, ad_pf)):
        save_file(tensors, str(d / "adapter_model.safetensors"))
        (d / "adapter_config.json").write_text(json.dumps({"r": _R, "lora_alpha": int(_SCALING * _R)}))

    _MOD.merge_checkpoint(bdir, adir_tr, out_tr, torch.device("cpu"))
    _MOD.merge_checkpoint(bdir, adir_pf, out_pf, torch.device("cpu"))

    m_tr, m_pf = _read_sharded(out_tr), _read_sharded(out_pf)
    assert set(m_tr) == set(m_pf)
    assert all(torch.equal(m_tr[k], m_pf[k]) for k in m_tr)
    assert all(v.dtype == torch.bfloat16 for v in m_tr.values())
    assert not any(k.endswith(("_scale", "_amax", "_denominator")) for k in m_tr)
    assert not (out_tr / "hf_quant_config.json").exists()
    assert "quantization_config" not in json.loads((out_tr / "config.json").read_text())["text_config"]

    w13_0 = _ref_nvfp4(
        sh0["model.llm.layers.0.mlp.experts.w13_weight"],
        sh0["model.llm.layers.0.mlp.experts.w13_weight_scale"],
        sh1["model.llm.layers.0.mlp.experts.w13_weight_amax"],
        sh1["model.llm.layers.0.mlp.experts.w13_weight_outer_scale_denominator"],
    )
    a1 = ad_tr["base_model.model.layers.0.moe.experts.w1.lora_A.weight"].float()
    b1 = ad_tr["base_model.model.layers.0.moe.experts.w1.lora_B.weight"].float()
    a3 = ad_tr["base_model.model.layers.0.moe.experts.w3.lora_A.weight"].float()
    b3 = ad_tr["base_model.model.layers.0.moe.experts.w3.lora_B.weight"].float()
    for e in range(_E):
        assert torch.equal(m_tr["model.llm.layers.0.mlp.experts.w13_weight"][e, 0::2], (w13_0[e, 0::2] + _SCALING * (a1 @ b1[e]).T).to(torch.bfloat16))
        assert torch.equal(m_tr["model.llm.layers.0.mlp.experts.w13_weight"][e, 1::2], (w13_0[e, 1::2] + _SCALING * (a3 @ b3[e]).T).to(torch.bfloat16))

    w2_1 = _ref_mxfp8(sh1["model.llm.layers.1.mlp.experts.w2_weight"], sh1["model.llm.layers.1.mlp.experts.w2_weight_scale"])
    a2 = ad_tr["base_model.model.layers.1.moe.experts.w2.lora_A.weight"].float()
    b2 = ad_tr["base_model.model.layers.1.moe.experts.w2.lora_B.weight"].float()
    for e in range(_E):
        assert torch.equal(m_tr["model.llm.layers.1.mlp.experts.w2_weight"][e], (w2_1[e] + _SCALING * (a2[e] @ b2).T).to(torch.bfloat16))


def test_unmatched_adapter_key_raises(tmp_path: Path) -> None:
    bdir, adir = tmp_path / "b", tmp_path / "a"
    bdir.mkdir()
    adir.mkdir()
    save_file({"model.llm.layers.0.attn.wq_du.weight": torch.zeros(64, _H, dtype=torch.bfloat16)}, str(bdir / "model.safetensors"))
    save_file(
        {
            "base_model.model.model.llm.layers.99.attn.wq_du.lora_A.weight": torch.ones(_R, _H),
            "base_model.model.model.llm.layers.99.attn.wq_du.lora_B.weight": torch.ones(64, _R),
        },
        str(adir / "adapter_model.safetensors"),
    )
    (adir / "adapter_config.json").write_text(json.dumps({"r": _R, "lora_alpha": 16}))
    with pytest.raises(RuntimeError, match="Unmatched adapter tensors"):
        _MOD.merge_checkpoint(bdir, adir, tmp_path / "o", torch.device("cpu"))
