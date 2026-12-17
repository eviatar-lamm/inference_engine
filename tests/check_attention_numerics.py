"""Compare QKV projection and in-place causal attention with independent NumPy references."""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np

from check_model_numerics import ROOT, tensor_json


def softmax(x):
    shifted = x - x.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=-1, keepdims=True)


def causal_attention(q, k, v):
    """Inputs are [heads, tokens, head_dim]; overwrite Q with the attention output."""
    scores = q @ k.swapaxes(-1, -2) / np.sqrt(q.shape[-1])
    future = np.triu(np.ones(scores.shape[-2:], dtype=bool), k=1)
    q[...] = softmax(np.where(future, -np.inf, scores)) @ v


def project_qkv(x, weight, bias, heads):
    projected = x @ weight + bias
    tokens, width = x.shape
    return [part.reshape(tokens, heads, width // heads).transpose(1, 0, 2)
            for part in np.split(projected, 3, axis=-1)]


def cases():
    rng = np.random.default_rng(20261210)
    for name, tokens, width, heads, bias_only in (
        ("single_token", 1, 4, 1, False),
        ("one_head", 3, 4, 1, False),
        ("single_token_multi_head", 1, 4, 2, False),
        ("multi_head", 3, 4, 2, False),
        ("bias_only", 3, 4, 2, True),
        ("three_heads", 4, 6, 3, False),
    ):
        # Quarter-integers are exactly representable as FP32; the reference uses FP64.
        x = rng.integers(-4, 5, size=(tokens, width)).astype(np.float64) / 4
        weight = rng.integers(-4, 5, size=(width, 3 * width)).astype(np.float64) / 4
        bias = np.arange(3 * width, dtype=np.float64) / 4 - 1
        if bias_only:
            x.fill(0)
        request = {"operation": "qkv", "heads": heads, "input": tensor_json(x),
                   "weight": tensor_json(weight), "bias": tensor_json(bias)}
        q, k, v = project_qkv(x, weight, bias, heads)
        expected = {"Q": q, "K": k, "V": v, "input": x, "weight": weight, "bias": bias}
        yield f"qkv.{name}", request, expected
        if name == "multi_head":
            attended_q = q.copy()
            causal_attention(attended_q, k, v)
            pipeline = ({**request, "operation": "qkv_attention"},
                        {**expected, "Q": attended_q, "Q_storage_preserved": True})

    yield "attention.qkv_pipeline", *pipeline
    for name, heads, tokens, width in (
        ("single_token", 1, 1, 2),
        ("uniform_prefix", 1, 3, 2),
        ("nonsymmetric_keys", 1, 3, 2),
        ("multi_head", 2, 3, 2),
        ("head_dim_scaling", 1, 2, 4),
        ("future_sentinel", 1, 4, 2),
        ("large_logits", 1, 3, 2),
    ):
        q, k, v = [rng.integers(-4, 5, size=(heads, tokens, width)).astype(np.float64) / 4
                   for _ in range(3)]
        if name == "single_token":
            q.fill(-1)
            v.fill(3)
        elif name == "uniform_prefix":
            q.fill(0)
            k.fill(0)
            v[0] = [[1, 2], [3, 6], [9, 18]]
        elif name == "head_dim_scaling":
            q.fill(1)
            k[0] = [[0, 0, 0, 0], [1, 1, 1, 1]]
            v[0] = [[0, 0, 0, 0], [2, 4, 6, 8]]
        elif name == "future_sentinel":
            v[0, -1] = [1000, -1000]
        elif name == "large_logits":
            q *= 1000
            k *= 1000
        request = {"operation": "causal_attention", "Q": tensor_json(q),
                   "K": tensor_json(k), "V": tensor_json(v)}
        causal_attention(q, k, v)
        yield f"attention.{name}", request, {"Q": q, "K": k, "V": v, "Q_storage_preserved": True}

    scores = np.arange(9, dtype=np.float64).reshape(3, 3) - 4
    masked = np.where(np.triu(np.ones((3, 3), dtype=bool), k=1), -np.inf, scores)
    yield "attention.causal_mask", {"operation": "causal_mask", "input": tensor_json(scores)}, {"output": masked}
    for name, scores in (
        ("softmax_rows", [[-2, 0, 1], [3, -1, 2], [0, 0, 0]]),
        ("softmax_large_logits", [[-1001, -1000, -999], [1001, 1000, 999]]),
    ):
        scores = np.asarray(scores, dtype=np.float64)
        yield f"attention.{name}", {"operation": "softmax", "input": tensor_json(scores)}, {"output": softmax(scores)}


def compare(output, expected, *, atol=1e-5, rtol=1e-5):
    failures = []
    max_error = 0.0
    for field, reference in expected.items():
        value = output[field]
        if isinstance(reference, bool):
            if value is not reference:
                failures.append(f"{field}: expected={reference}, got={value}")
            continue
        if value["shape"] != list(reference.shape):
            failures.append(f"{field}: shape={value['shape']}, expected={list(reference.shape)}")
            continue
        actual = np.asarray(value["data"], dtype=np.float64).reshape(reference.shape)
        finite = np.isfinite(reference)
        error = np.abs(actual[finite] - reference[finite])
        field_error = float(error.max()) if error.size else 0.0
        max_error = max(max_error, field_error) if np.isfinite(field_error) else float("inf")
        if not np.allclose(actual, reference, atol=atol, rtol=rtol, equal_nan=False):
            outside = int((~np.isclose(actual, reference, atol=atol, rtol=rtol, equal_nan=False)).sum())
            failures.append(f"{field}: max_abs_error={field_error:.9g}, "
                            f"outside_tolerance={outside}/{actual.size} (atol={atol:g}, rtol={rtol:g}), "
                            f"nonfinite={int((~np.isfinite(actual)).sum())}")
    return failures, max_error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runner", type=Path)
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models/gpt2")
    parser.add_argument("--group", choices=("all", "qkv", "attention"), default="all")
    parser.add_argument("--case", help="Run a single named case")
    args = parser.parse_args()
    selected = [(name, request, expected) for name, request, expected in cases()
                if (args.group == "all" or name.startswith(args.group + "."))
                and (args.case is None or name == args.case)]
    if not selected:
        parser.error("no matching cases")
    failures = 0
    for name, request, expected in selected:
        try:
            result = subprocess.run([str(args.runner.resolve()), str(args.model_dir.resolve())],

                                    input=json.dumps(request), text=True, capture_output=True, timeout=30)
            # print(result.stdout, end="")
            # print(result.stderr, end="")
        except subprocess.TimeoutExpired:
            print(f"FAIL {name}: timed out", flush=True)
            failures += 1
            continue
        if result.returncode:
            print(f"FAIL {name}: exit={result.returncode}, {result.stderr.strip()[-1000:]}", flush=True)
            failures += 1
            continue
        try:
            output = json.loads(result.stdout.rsplit("NUMERICS ", 1)[1])
            errors, max_error = compare(output, expected)
        except (ValueError, KeyError, IndexError) as error:
            errors, max_error = [f"invalid runner output: {error}"], float("inf")
        failures += bool(errors)
        print(f"{'FAIL' if errors else 'PASS'} {name}: " +
              ("; ".join(errors) if errors else f"max_abs_error={max_error:.9g}"), flush=True)
    print(f"{len(selected) - failures}/{len(selected)} passed (atol=1e-5, rtol=1e-5)")
    return int(failures != 0)


if __name__ == "__main__":
    raise SystemExit(main())
