# inference_engine

A C++23 CPU inference engine with GPT-2 as its first model. It implements tensor
storage and kernels, checkpoint loading, byte-level BPE tokenization, and a
decoder forward pass with greedy text generation.

The project is under active development. Individual attention and MLP branches
have numerical reference tests; full-model logits and generated-token parity
remain to be validated.

## Features

- **Tensor storage and views:** shared buffers with shapes, element strides,
  offsets, logical iteration, and exclusive-stop slicing.
- **Copy and move semantics:** shallow copy construction and assignment,
  explicit deep copies with `copy()`, writes through views with `copy_from()`,
  and move construction and assignment.
- **F32 operations:** elementwise arithmetic, in-place addition, reshape,
  transpose, sum, mean, population variance, maximum, and argmax.
- **Matrix multiplication:** blocked dense 2D kernels and a stride-aware path
  for sliced and transposed inputs, including rectangular matrices.
- **Checkpoint loading:** safetensors headers and named weight buffers, GPT-2
  configuration, and a cached dense transpose of the tied embedding weights.
- **Tokenizer:** GPT-2 vocabulary, byte-to-Unicode mapping, ranked BPE merges,
  encoding, and decoding. Pretokenization currently uses `std::regex` character
  classes rather than full Unicode-category matching.
- **GPT-2 inference:** token and position embeddings, row-wise layer norm,
  multi-head causal attention, tanh GELU, MLP projections, residual additions,
  final normalization, vocabulary logits, and greedy selection until EOS.

## Tensor semantics

Copies and views share their underlying allocation. Mutating a view changes
the parent; assigning a tensor rebinds its descriptor. Use `copy_from()` or
`add()` to update values through a temporary row view.

```cpp
Tensor tensor({2, 4});
auto view = tensor[Slice{}, Slice{0, 3, 2}];
// Shape {2, 2}, strides {4, 2}: columns 0 and 2, with stop 3 excluded.

Tensor shared = tensor;          // Shallow copy; shares the allocation.
Tensor independent = view.copy(); // Deep copy in dense logical order.
auto second_row = tensor({1});
tensor({0}).add(second_row);
```

`add()` takes a mutable lvalue reference, so its source view is named above.

Contiguous reshapes preserve storage and offset. Reshaping a noncontiguous
tensor first materializes its logical values into dense storage. Transpose
permutes metadata without moving elements. `get_raw<T>()` already includes the
view's offset; strides still apply when accessing subsequent elements.

`Tensor::std()` currently returns **population variance**, despite its name.
Numerical kernels target F32. Overlapping `copy_from` regions, empty-input
copying, and non-F32 copying are deferred cases.

## Build and run

Requires CMake 3.18 or newer and a C++23 compiler with multidimensional subscript
support. Python and NumPy are needed for numerical reference tests; the engine
itself runs as a native executable.

From the repository root, prepare the optional Python tooling and model assets:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install numpy huggingface_hub
.venv/bin/python - <<'PY'
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="openai-community/gpt2",
    local_dir="models/gpt2",
    allow_patterns=["model.safetensors", "config.json", "vocab.json", "merges.txt"],
)
PY
```

Both the executable and reference tests expect these assets in `models/gpt2`.
The existing `install_model.py` helper downloads into `models/` directly; the
command above uses the directory expected by the current executable.

```sh
cmake -S . -B build-tests -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
  -DPython3_EXECUTABLE="$PWD/.venv/bin/python"
cmake --build build-tests -j 2
./build-tests/inference
```

Run from the repository root so the relative model path resolves correctly.
The example prompt is set in [`src/main.cpp`](src/main.cpp). Generation
recomputes the entire prefix on each step and currently stops on EOS, with no
KV cache or configurable generation limit.

## Tests and progress

Latest verified results as of December 17, 2026:

| Area | Result | Coverage |
| --- | --- | --- |
| Tensor operations in the current scope | 88/88 CTest cases pass | Ownership, views, arithmetic, reshape, transpose, reductions, dense and strided matmul |
| English/ASCII tokenizer | Reference suite passes | 35 token-ID fixtures |
| Transformer attention branch | 8/8 NumPy cases pass | First/middle/last layers, causal masking, head layouts, projection biases, input/weight preservation |
| MLP branch | 8/8 NumPy cases pass | Layer norm, both projections and biases, GELU, independent rows, input/weight preservation |

The tensor count excludes four deferred `copy_from` tests: two overlapping
storage cases, one empty-input case, and one I8 case. The full CTest inventory
contains 99 entries, including six model reference suites and the tokenizer
suite; the table does not claim that every registered test has passed.

Run the verified tensor scope and tokenizer reference:

```sh
ctest --test-dir build-tests -R '^(tensor\.|tokenizer\.)' \
  -E '^tensor\.copy_from_(overlap_forward|overlap_transpose|empty|int8)$' \
  --output-on-failure
```

Run the two model branches against NumPy using the local GPT-2 checkpoint:

```sh
ctest --test-dir build-tests \
  -R '^model\.(transformer_block|mlp_block)_numpy_reference$' \
  --output-on-failure
```

Both branch comparisons use `abs(actual - reference) <= 5e-5 +
1e-5 * abs(reference)` to allow FP32 rounding against FP64 references. Input
and checkpoint preservation checks remain exact. The attention branch excludes
the residual addition and MLP, which run separately in `predict_next()`.

List every test, or run the complete suite including deferred cases:

```sh
ctest --test-dir build-tests -N
ctest --test-dir build-tests --output-on-failure
```

See [`tests/README.md`](tests/README.md) for individual test commands, reference
formulas, and sanitizer setup. Some older result notes there describe earlier
implementation revisions; the table above records the latest verified scope.

## Next steps

1. Compare complete forward-pass logits and generated token IDs with an
   independent GPT-2 implementation.
2. Expand tokenizer validation to decoding and Unicode inputs.
3. Add generation controls, context-length handling, and a KV cache.
4. Strengthen checkpoint validation and complete the legacy `get_layer()` lookup.

## Source layout

- [`include/`](include/): tensor, storage, model, tokenizer, and loader interfaces,
  documented with LLVM-style Doxygen comments.
- [`src/`](src/): F32 kernels, GPT-2 forward pass, tokenization, checkpoint loading,
  and the example executable.
- [`tests/`](tests/): C++ tests, NumPy references, and tokenizer fixtures.
- `models/gpt2/`: local checkpoint, configuration, and tokenizer assets.
