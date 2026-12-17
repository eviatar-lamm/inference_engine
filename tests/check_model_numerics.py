"""Compare the C++ embedding and layer norm stages with NumPy FP32 references."""

import argparse
import json
from pathlib import Path
import struct
import subprocess

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def load_weights(path):
    # Read the checkpoint independently of the C++ safetensors loader.
    with path.open("rb") as stream:
        header_size = struct.unpack("<Q", stream.read(8))[0]
        header = json.loads(stream.read(header_size))
    weights = {}
    for name in ("wte.weight", "wpe.weight", "h.0.ln_1.weight", "h.0.ln_1.bias"):
        entry = header[name]
        if entry["dtype"] != "F32":
            raise ValueError(f"{name}: expected FP32 checkpoint")
        weights[name] = np.memmap(path, mode="r", dtype="<f4",
                                  offset=8 + header_size + entry["data_offsets"][0],
                                  shape=tuple(entry["shape"]))
    return weights


def layer_norm(x, gamma, bias, epsilon):
    mean = x.mean(axis=-1, keepdims=True)
    variance = x.var(axis=-1, keepdims=True, ddof=0)
    return (x - mean) / np.sqrt(variance + np.float32(epsilon)) * gamma + bias


def tensor_json(array):
    array = np.asarray(array, dtype=np.float32)
    return {"shape": list(array.shape), "data": array.ravel().tolist()}


def cases(weights, config):
    wte, wpe = weights["wte.weight"], weights["wpe.weight"]
    context = min(config["n_ctx"], len(wpe))
    for name, tokens in (
        ("single", [15496]),
        ("repeated", [42, 42, 42, 42]),
        ("mixed", [0, 15496, 11, 995, 50256]),
        ("full_context", [42] * context),
        ("empty", []),
    ):
        expected = wte[np.asarray(tokens, dtype=np.int64)] + wpe[:len(tokens)]
        yield f"embedding.{name}", {"operation": "embedding", "tokens": tokens}, expected
        if tokens:
            expected_norm = layer_norm(expected, weights["h.0.ln_1.weight"],
                                       weights["h.0.ln_1.bias"], config["layer_norm_epsilon"])
            yield f"embedding_norm.{name}", {"operation": "embedding_norm", "tokens": tokens}, expected_norm

    rng = np.random.default_rng(20261126)
    for name, x, gamma, bias in (
        ("integer_mean", [[1, 2, 3]], [1, 1, 1], [0, 0, 0]),
        ("epsilon_sign", [[-0.01, 0, 0.01]], [1, 1, 1], [0, 0, 0]),
        ("fractional_mean", [[1, 2, 4], [-1, -2, -4]], [1, 1, 1], [0, 0, 0]),
        ("affine", [[0.2, 1.4, -0.7, 2.1], [7.2, 8.4, 6.3, 9.1]],
         [0.5, -2, 0, 1.25], [1, -0.5, 2, 0]),
        ("constant", [[2.5, 2.5, 2.5, 2.5]], [1, 2, 3, 4], [0.1, -0.2, 0.3, -0.4]),
        ("near_constant", [[0.0001, 0.0002, 0.0003, 0.0004]], [1, 1, 1, 1], [0, 0, 0, 0]),
        ("width_one", [[1.5], [-3.25]], [2], [0.75]),
        ("independent_rows", [[1, 2, 3, 4], [11, 12, 13, 14], [-4, -2, 0, 2]],
         [1, 1, 1, 1], [0, 0, 0, 0]),
        ("zero_gamma", [[0.5, -1, 2, 4], [4, 0, -3, 1]], [0, 0, 0, 0], [1, -2, 0.5, 3]),
        ("zero_constant", [[0, 0, 0, 0], [0, 0, 0, 0]], [1, -2, 0.5, 3], [1, 2, -1, 0]),
        ("epsilon_override", [[-1, 0, 1]], [1, 1, 1], [0, 0, 0]),
        ("random_gpt2_width", rng.normal(size=(7, 768)), rng.normal(size=768), rng.normal(size=768)),
        ("rank_three", rng.normal(size=(2, 3, 4)), [1, 2, 3, 4], [0, 1, 0, -1]),
        ("rank_one", [1, 2, 4], [1, 1, 1], [0, 0, 0]),
    ):
        x, gamma, bias = (np.asarray(a, dtype=np.float32) for a in (x, gamma, bias))
        request = {"operation": "layer_norm", "input": tensor_json(x),
                   "gamma": tensor_json(gamma), "bias": tensor_json(bias)}
        epsilon = config["layer_norm_epsilon"]
        if name == "epsilon_override":
            epsilon = request["epsilon"] = 0.25
        yield f"layer_norm.{name}", request, layer_norm(x, gamma, bias, epsilon)

    for name, source, bounds, transpose in (
        ("offset_view", np.arange(20, dtype=np.float32).reshape(5, 4) - 5,
         [[1, 4, 1], [0, 4, 1]], False),
        ("stepped_view", np.arange(24, dtype=np.float32).reshape(3, 8) / 4 - 2,
         [[0, 3, 1], [1, 8, 2]], False),
        ("transposed_view", np.arange(12, dtype=np.float32).reshape(3, 4) / 4,
         None, True),
    ):
        x = source.T if transpose else source[tuple(slice(*axis) for axis in bounds)]
        gamma = np.linspace(0.5, 1.5, x.shape[-1], dtype=np.float32)
        bias = np.arange(x.shape[-1], dtype=np.float32) / 8
        request = {"operation": "layer_norm", "input": tensor_json(source),
                   "gamma": tensor_json(gamma), "bias": tensor_json(bias)}
        if transpose:
            request["input_transpose"] = True
        else:
            request["input_slice"] = bounds
        yield f"layer_norm.{name}", request, layer_norm(x, gamma, bias, config["layer_norm_epsilon"])

    x = rng.normal(size=(3, config["n_embd"])).astype(np.float32)
    gamma, bias = weights["h.0.ln_1.weight"], weights["h.0.ln_1.bias"]
    request = {"operation": "layer_norm", "input": tensor_json(x),
               "gamma": tensor_json(gamma), "bias": tensor_json(bias)}
    yield "layer_norm.learned_affine", request, layer_norm(x, gamma, bias, config["layer_norm_epsilon"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runner", type=Path)
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models/gpt2")
    parser.add_argument("--group", choices=("all", "layer_norm"), default="all")
    args = parser.parse_args()
    config = json.loads((args.model_dir / "config.json").read_text())
    weights = load_weights(args.model_dir / "model.safetensors")
    failures = 0
    total = 0
    for name, request, expected in cases(weights, config):
        # batch_layer_norm documents 2D [tokens, width] inputs. Keep older
        # rank-one/rank-three probes in the full suite, outside this group.
        if args.group == "layer_norm" and (request["operation"] != "layer_norm" or expected.ndim != 2):
            continue
        total += 1
        # Separate processes keep a crashing shape case from hiding other results.
        try:
            result = subprocess.run([str(args.runner.resolve()), str(args.model_dir.resolve())],
                                    input=json.dumps(request), text=True, capture_output=True, timeout=30)
        except subprocess.TimeoutExpired:
            print(f"FAIL {name}: timed out", flush=True)
            failures += 1
            continue
        if result.returncode:
            print(f"FAIL {name}: exit={result.returncode} {result.stderr.strip()}", flush=True)
            failures += 1
            continue
        try:
            output = json.loads(result.stdout.rsplit("NUMERICS ", 1)[1])
        except (ValueError, IndexError) as error:
            print(f"FAIL {name}: invalid runner output: {error}", flush=True)
            failures += 1
            continue
        if output["shape"] != list(expected.shape):
            print(f"FAIL {name}: shape={output['shape']}, expected={list(expected.shape)}", flush=True)
            failures += 1
            continue
        # nlohmann/json writes non-finite floats as null; NumPy maps these to NaN.
        actual = np.asarray(output["data"], dtype=np.float32).reshape(expected.shape)
        finite = np.isfinite(actual)
        error = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
        max_error = float(error.max()) if error.size else 0.0
        passed = np.allclose(actual, expected, rtol=1e-5, atol=1e-5, equal_nan=False)
        unchanged = True
        if request["operation"] == "layer_norm":
            for field in ("input", "gamma", "bias"):
                original = request[field]
                original = np.asarray(original["data"], dtype=np.float32).reshape(original["shape"])
                if field == "input":
                    if "input_slice" in request:
                        original = original[tuple(slice(*axis) for axis in request["input_slice"])]
                    if request.get("input_transpose"):
                        original = original.T
                after = output[field]
                unchanged &= after["shape"] == list(original.shape) and np.array_equal(
                    np.asarray(after["data"], dtype=np.float32).reshape(original.shape), original)
        passed &= unchanged
        failures += not passed
        print(f"{'PASS' if passed else 'FAIL'} {name}: values={actual.size}, "
              f"max_abs_error={max_error:.9g}, nonfinite={int((~finite).sum())}, inputs_unchanged={unchanged}", flush=True)
    print(f"{total - failures}/{total} passed (rtol=1e-5, atol=1e-5)")
    return int(failures != 0)


if __name__ == "__main__":
    raise SystemExit(main())
