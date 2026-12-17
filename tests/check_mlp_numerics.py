"""Check the MLP branch against NumPy using the local GPT-2 checkpoint."""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np

from check_attention_numerics import compare
from check_model_numerics import ROOT, layer_norm, tensor_json
from check_transformer_numerics import load_block_weights


# Match the allowance for compounded FP32 rounding in the attention branch.
ATOL = 5e-5
RTOL = 1e-5
WEIGHT_SUFFIXES = ("ln_2.weight", "ln_2.bias", "mlp.c_fc.weight",
                   "mlp.c_fc.bias", "mlp.c_proj.weight", "mlp.c_proj.bias")


def mlp_block(x, weights, config):
    normalized = layer_norm(x, weights["ln_2.weight"], weights["ln_2.bias"],
                            config["layer_norm_epsilon"])
    hidden = normalized @ weights["mlp.c_fc.weight"] + weights["mlp.c_fc.bias"]
    activated = 0.5 * hidden * (1 + np.tanh(np.sqrt(2 / np.pi) *
                                          (hidden + 0.044715 * hidden ** 3)))
    # The residual addition is performed by predict_next, outside this branch.
    return activated @ weights["mlp.c_proj.weight"] + weights["mlp.c_proj.bias"]


def cases(config):
    rng = np.random.default_rng(20261217)
    width = config["n_embd"]
    yield "single_token", 0, np.linspace(-1, 1, width, dtype=np.float32)[None, :]
    multiple = rng.normal(size=(4, width)).astype(np.float32)
    yield "multiple_tokens", 0, multiple
    yield "zero_input", 0, np.zeros((2, width), dtype=np.float32)
    yield "constant_rows", 0, np.repeat(np.array([[2.5], [-3.25]], dtype=np.float32), width, axis=1)
    repeated = rng.normal(size=(1, width)).astype(np.float32)
    yield "repeated_rows", 0, np.repeat(repeated, 3, axis=0)
    yield "middle_layer", config["n_layer"] // 2, rng.normal(size=(3, width)).astype(np.float32)
    yield "last_layer", config["n_layer"] - 1, rng.normal(size=(2, width)).astype(np.float32)
    changed = multiple.copy()
    changed[-1] = rng.normal(size=width).astype(np.float32) * 20
    yield "independent_rows", 0, changed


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
    original_rows = None
    failures = 0
    for name, layer, x in selected:
        if layer not in weights_by_layer:
            weights_by_layer[layer] = load_block_weights(args.model_dir, layer, WEIGHT_SUFFIXES)
        expected = mlp_block(x.astype(np.float64), weights_by_layer[layer], config)
        request = {"operation": "mlp_block", "layer": layer, "input": tensor_json(x)}
        try:
            result = subprocess.run([str(args.runner.resolve()), str(args.model_dir.resolve())],
                                    input=json.dumps(request), text=True, capture_output=True, timeout=30)
            if result.returncode:
                raise ValueError(f"exit={result.returncode}: {result.stderr.strip()[-1000:]}")
            output = json.loads(result.stdout.rsplit("NUMERICS ", 1)[1])
            errors, max_error = compare(output, {"output": expected, "input": x,
                                                 "weights_unchanged": True}, atol=ATOL, rtol=RTOL)
            if output["input"] != request["input"]:
                errors.append("input changed")
            actual = np.asarray(output["output"]["data"], dtype=np.float64).reshape(expected.shape)
            if name == "multiple_tokens":
                original_rows = actual[:-1].copy()
            elif name == "independent_rows" and original_rows is not None:
                if not np.array_equal(actual[:-1], original_rows):
                    errors.append("changing one row changed other rows")
        except (subprocess.TimeoutExpired, ValueError, KeyError, IndexError) as error:
            errors, max_error = [str(error)], float("inf")
        failures += bool(errors)
        print(f"{'FAIL' if errors else 'PASS'} mlp_block.{name}: " +
              ("; ".join(errors) if errors else f"max_abs_error={max_error:.9g}"), flush=True)
    print(f"{len(selected) - failures}/{len(selected)} passed (atol={ATOL:g}, rtol={RTOL:g})")
    return int(failures != 0)


if __name__ == "__main__":
    raise SystemExit(main())
