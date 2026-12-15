import numpy as np
import huggingface_hub
import json
import struct
import argparse

from pathlib import Path

def project_qkv(x, weight, bias, heads):
    projected = x @ weight + bias
    tokens, width = x.shape
    return [part.reshape(tokens, heads, width // heads).transpose(1, 0, 2)
            for part in np.split(projected, 3, axis=-1)]


def load_weights(path):
    # Read the checkpoint independently of the C++ safetensors loader.
    with path.open("rb") as stream:
        header_size = struct.unpack("<Q", stream.read(8))[0]
        header = json.loads(stream.read(header_size))
    weights = {}
    for name in ('h.0.attn.c_attn.weight', 'h.0.attn.c_attn.bias', "h.0.ln_1.weight", "h.0.ln_1.bias"):
        entry = header[name]
        if entry["dtype"] != "F32":
            raise ValueError(f"{name}: expected FP32 checkpoint")
        weights[name] = np.memmap(path, mode="r", dtype="<f4",
                                  offset=8 + header_size + entry["data_offsets"][0],
                                  shape=tuple(entry["shape"]))
    return weights


def softmax(x):
    shifted = x - x.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=-1, keepdims=True)


def causal_attention(q, k, v):
    print(q.shape, k.swapaxes(-1, -2).shape)
    """Inputs are [heads, tokens, head_dim]; overwrite Q with the attention output."""
    scores = q @ k.swapaxes(-1, -2) / np.sqrt(q.shape[-1])
    print(scores.shape)
    future = np.triu(np.ones(scores.shape[-2:], dtype=bool), k=1)
    q[...] = softmax(np.where(future, -np.inf, scores)) @ v


def project_qkv(x, weight, bias, heads):
    projected = x @ weight + bias
    tokens, width = x.shape
    return [part.reshape(tokens, heads, width // heads).transpose(1, 0, 2)
            for part in np.split(projected, 3, axis=-1)]




ndim = 768
norm = np.zeros((10,ndim)) -1
# attn = np.zeros((ndim,3*ndim)) + 1
# bias = np.zeros((3*ndim)) + 1

x = load_weights(Path("/Users/eviatarlamm/Documents/projects/inference_engine/models/gpt2/model.safetensors"))


# print(x.keys())
attn = x['h.0.attn.c_attn.weight']
bias = x['h.0.attn.c_attn.bias']
q,k,v = project_qkv(norm, attn, bias, 12)

causal_attention(q,k,v)
# print(q[0,0])

print(q[2,0])




a = np.ones((5,2,2))
b = np.ones((5,2,2))

a[0,0,0] = 3

# print((a @ b)) 