"""Compare the model's attention branch with a NumPy reference and GPT-2 weights."""

import argparse
import json
from pathlib import Path
import struct
import subprocess

import numpy as np

from check_attention_numerics import causal_attention, compare, project_qkv
from check_model_numerics import ROOT, layer_norm, tensor_json


# Several FP32 matrix products and reductions are compared with FP64. Allow
# small absolute rounding errors near zero while keeping the relative bound.
# NumPy's own FP32 pipeline also exceeds atol=1e-5 on the last-layer fixture.
ATOL = 5e-5
RTOL = 1e-5


def load_block_weights(model_dir, layer, suffixes=("ln_1.weight", "ln_1.bias", "attn.c_attn.weight",
                                                 "attn.c_attn.bias", "attn.c_proj.weight", "attn.c_proj.bias")):
    path = model_dir / "model.safetensors"
    with path.open("rb") as stream:
        header_size = struct.unpack("<Q", stream.read(8))[0]
        header = json.loads(stream.read(header_size))
    weights = {}
    for suffix in suffixes:
        entry = header[f"h.{layer}.{suffix}"]
        if entry["dtype"] != "F32":
            raise ValueError(f"{suffix}: reference requires F32 checkpoint weights")
        weights[suffix] = np.memmap(path, mode="r", dtype="<f4",
                                   offset=8 + header_size + entry["data_offsets"][0],
                                   shape=tuple(entry["shape"])).astype(np.float64)
    return weights


def transformer_block(x, weights, config):
    normalized = layer_norm(x, weights["ln_1.weight"], weights["ln_1.bias"],
                            config["layer_norm_epsilon"])
    q, k, v = project_qkv(normalized, weights["attn.c_attn.weight"],
                          weights["attn.c_attn.bias"], config["n_head"])
    causal_attention(q, k, v)
    merged = q.transpose(1, 0, 2).reshape(x.shape)
    # transformer_block returns only the attention branch. Residuals and the
    # MLP are called separately by predict_next and are outside this contract.
    return merged @ weights["attn.c_proj.weight"] + weights["attn.c_proj.bias"]


def cases(config):
    rng = np.random.default_rng(20261216)
    width = config["n_embd"]
    yield "single_token", 0, np.linspace(-1, 1, width, dtype=np.float32)[None, :]
    yield "multiple_tokens", 0, rng.normal(size=(4, width)).astype(np.float32)
    yield "zero_input", 0, np.zeros((2, width), dtype=np.float32)
    repeated = rng.normal(size=(1, width)).astype(np.float32)
    yield "repeated_rows", 0, np.repeat(repeated, 3, axis=0)
    yield "middle_layer", config["n_layer"] // 2, rng.normal(size=(3, width)).astype(np.float32)
    yield "last_layer", config["n_layer"] - 1, rng.normal(size=(2, width)).astype(np.float32)
    prefix = rng.normal(size=(4, width)).astype(np.float32)
    yield "causal_original", 0, prefix
    changed = prefix.copy()
    changed[-1] = rng.normal(size=width).astype(np.float32) * 20
    yield "causal_changed_future", 0, changed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runner", type=Path)
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models/gpt2")
    parser.add_argument("--case", help="Run a single named case")
    args = parser.parse_args()
    config = json.loads((args.model_dir / "config.json").read_text())
    selected = [(name, layer, x) for name, layer, x in cases(config)
                if args.case is None or name == args.case]
    if not selected:
        parser.error("no matching cases")
    weights_by_layer = {}
    causal_prefix = None
    failures = 0
    for name, layer, x in selected:
        if layer not in weights_by_layer:
            weights_by_layer[layer] = load_block_weights(args.model_dir, layer)
        expected = transformer_block(x.astype(np.float64), weights_by_layer[layer], config)
        request = {"operation": "transformer_block", "layer": layer, "input": tensor_json(x)}
        try:
            result = subprocess.run([str(args.runner.resolve()), str(args.model_dir.resolve())],
                                    input=json.dumps(request), text=True, capture_output=True,
                                    timeout=30)
            if result.returncode:
                raise ValueError(f"exit={result.returncode}: {result.stderr.strip()[-1000:]}")
            output = json.loads(result.stdout.rsplit("NUMERICS ", 1)[1])
            errors, max_error = compare(output, {"output": expected, "input": x,
                                                 "weights_unchanged": True}, atol=ATOL, rtol=RTOL)
            # Input preservation is exact, independent of numerical tolerances.
            if output["input"] != request["input"]:
                errors.append("input changed")
            actual = np.asarray(output["output"]["data"], dtype=np.float64).reshape(expected.shape)
            if name == "causal_original":
                causal_prefix = actual[:-1].copy()
            elif name == "causal_changed_future" and causal_prefix is not None:
                if not np.allclose(actual[:-1], causal_prefix, atol=1e-5, rtol=1e-5):
                    errors.append("changing a future token changed earlier outputs")
        except (subprocess.TimeoutExpired, ValueError, KeyError, IndexError) as error:
            errors, max_error = [str(error)], float("inf")
        failures += bool(errors)
        print(f"{'FAIL' if errors else 'PASS'} transformer_block.{name}: " +
              ("; ".join(errors) if errors else f"max_abs_error={max_error:.9g}"), flush=True)
    print(f"{len(selected) - failures}/{len(selected)} passed (atol={ATOL:g}, rtol={RTOL:g})")
    return int(failures != 0)


if __name__ == "__main__":
    raise SystemExit(main())
