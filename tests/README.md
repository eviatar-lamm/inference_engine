# Tensor smoke test

```sh
cmake -S . -B build-tests -DBUILD_TESTING=ON
cmake --build build-tests --target tensor_tests
ctest --test-dir build-tests -L tensor_smoke --output-on-failure
```

The smoke group covers F32 allocation, indexing, iteration, arithmetic, shared
views, slicing, dense reshape, and copy/assignment behavior. Copy construction
and assignment are shallow: they share storage and preserve view metadata.
Metadata belongs to each tensor separately. Explicit `tensor.copy()` allocates
an independent dense tensor, including from offset/stepped views and transposes,
without modifying the source. Cases also cover const sources, scalars and empty
copies, assignment from a const source or temporary, storage lifetime,
reassignment, and self-assignment. Value checks inspect tensors by reference.
`get_raw<T>()` points to the tensor's first element, including its offset into
shared storage. View pointer checks include that offset; the matmul reference
uses the returned pointer directly without adding the offset again.

Run only the shallow/deep copy and assignment cases:

```sh
ctest --test-dir build-tests -R '^tensor\.(shallow_copy_|copy_|assign_)' --output-on-failure
```

The copy/assignment group passes 9/13 cases in normal and ASan/UBSan builds:
all four shallow copies, all four assignments, and the explicit empty copy pass.
The four nonempty explicit copies fail because `copy()` copies from the fresh
zero-filled allocation into the source. It must copy in the opposite direction.

Run the dedicated move constructor and move assignment cases:

```sh
ctest --test-dir build-tests -R '^tensor\.move_' --output-on-failure
```

These check storage transfer without copying, shape/dtype/layout metadata,
offset and stepped views with shared parent writes, storage lifetime, and empty
tensors. Empty move cases check metadata only and never iterate or read values.
All six move cases pass in the latest normal build.

Use the sanitized build below
with `-L tensor_smoke` to check memory safety too. All tensor cases have a ten-second
timeout so broken iteration cannot hang the run.

All slice tests use an inclusive start and exclusive stop: `Slice{0, 2}` selects
indices zero and one. An omitted stop selects through the end. Explicit stops
past the axis length are clipped. `slice_stop_exclusive` checks `[:2]`, `[0:4:2]`,
and stops at or beyond the axis length; `stepped_slice_remainder` checks rounding
up when the step does not divide the selected range. Copy, move, reshape, nested,
and multi-axis fixtures use the same convention.

The smoke group has 79 cases; the full tensor suite has 92 cases.
Before adding noncontiguous matmul cases, the full normal run passed 55/65:
four explicit copy cases and six reshape cases failed. Empty and mismatched-size reshape tests still expect the
previous contract of returning the original tensor; these are separate from
the copy-policy change.
`contiguous_slice` checks that full slices and consecutive full rows with a
nonzero offset remain contiguous and share storage. `stepped_slice` checks that
a slice with gaps remains noncontiguous.
Empty tensors are checked by shape and size without iterating or reading values.
Tests do not require exceptions;
failed checks print a message and exit unsuccessfully. The smoke group is a basic
functionality check, not full coverage of empty shapes or non-F32 copying.

# Tensor copy_from

```sh
cmake --build build-tests --target tensor_tests
ctest --test-dir build-tests -R '^tensor\.copy_from_' --output-on-failure
```

The ten cases check copying values into existing destination storage: dense F32,
strided source/destination views, both views, offsets, self-copy, overlapping
shifted/transposed views, empty tensors without iteration, and matching I8
tensors. The overlap cases expect the source's original logical values, so
earlier destination writes cannot alter values still to be read. The I8 case
must also be run with ASan/UBSan: a normal allocator can hide an out-of-bounds
float-sized copy into a byte tensor.

# Tensor argmax

```sh
cmake --build build-tests --target tensor_tests
ctest --test-dir build-tests -R '^tensor\.argmax_' --output-on-failure
```

The eleven F32 cases check logical coordinates of the global maximum, matching
`np.unravel_index(np.argmax(x), x.shape)`. Ties select the first maximum in logical
row-major order, as documented by [NumPy argmax](https://numpy.org/doc/stable/reference/generated/numpy.argmax.html).
Cases cover fractional and negative values, repeated maxima, matrices, rank-three
tensors, a scalar, offset and stepped views, transpose traversal order, and
infinities. Scalar coordinates are an empty vector; no empty tensors, NaN policy,
or exception expectations are tested. All eleven pass in normal and ASan/UBSan
builds.

# Tensor transpose

```sh
cmake --build build-tests --target tensor_tests
ctest --test-dir build-tests -R '^tensor\.transpose_' --output-on-failure
```

The nine cases treat `transpose(axes)` as a shared view: both shape and strides
must follow the given axis order, preserving dtype, storage, and offset. Cases
cover rectangular/square matrices, token/head exchange, a three-axis cycle,
identity and inverse permutations, offset and stepped slices, writes through to
the parent, and contiguity changes. Expected values are checked element by
element; a matching sum alone cannot satisfy the tests. No invalid permutations,
exception expectations, or empty-tensor iteration are tested. The existing `T()`
wrapper is a separate function and is not included in this group.

All nine transpose cases pass in the latest normal build.

# Tensor matmul

```sh
cmake --build build-tests --target tensor_tests
ctest --test-dir build-tests -R '^tensor\.matmul_' --output-on-failure
```

The original ten cases cover contiguous F32 matrices: square and rectangular products,
single-row/column outputs, negative and fractional values, sizes crossing the
four-row and 128-column block boundaries, and contiguous slices on either or both
inputs. Slice cases use exclusive stops and nonzero offsets, including a nested
slice. Six additional cases cover noncontiguous inputs: left/right transposes,
both inputs transposed, left/right stepped slices with nonzero offsets, and both
inputs sliced. This includes the attention pattern `Q @ K.T`. To run only these:

```sh
ctest --test-dir build-tests -R '^tensor\.matmul_noncontiguous_' --output-on-failure
```

The reference reads each matrix's logical values using its row and column
strides, with the offset already included in `get_raw()`. Inputs are passed to
matmul directly, without calling `.copy()` or materializing the views. Each case
compares against independent double-precision dot products with
`atol=1e-5, rtol=1e-5`, checks result layout and independent storage, and verifies
that input shapes, strides, offsets, and values are unchanged. There are no
exception expectations, empty inputs, or broadcasting cases.

For memory checks, build `tensor_tests` in the sanitized build below and use the
same `-R '^tensor\.matmul_'` filter with `UBSAN_OPTIONS=halt_on_error=1`.

All ten matmul cases pass in normal and ASan/UBSan builds with the current kernel
and the reference using offset-adjusted `get_raw()` pointers directly.
All six new noncontiguous cases fail in both builds: four abort with row-size
mismatches and two return incorrect values. The noncontiguous kernel multiplies
rows of the right input instead of its columns; it creates `t2T` but does not
use it for the dot products.

# Tensor reshape

Run the reshape cases without building the model or tokenizer tests:

```sh
cmake -S . -B build-tests -DBUILD_TESTING=ON
cmake --build build-tests --target tensor_tests
ctest --test-dir build-tests -R '^tensor\.reshape_' --output-on-failure
```

The 11 cases cover dense layout and shared writes, offset views and slices,
stepped views, contiguity metadata, gaps between rows, singleton axes, scalars,
empty shapes, and mismatched element counts. A flatten across gaps must preserve
the logical elements. The mismatched-size case checks the current behavior of
returning the original tensor.

To check memory safety and undefined behavior:

```sh
cmake -S . -B build-tests-sanitized -DBUILD_TESTING=ON \
  -DCMAKE_CXX_FLAGS="-g -fsanitize=address,undefined -fno-omit-frame-pointer"
cmake --build build-tests-sanitized --target tensor_tests
UBSAN_OPTIONS=halt_on_error=1 ctest --test-dir build-tests-sanitized \
  -R '^tensor\.reshape_' --output-on-failure
```

The empty reshape case expects rejection with the original shape and size. Empty-shape coverage
checks metadata only, including in the `empty_tensor` and `copy_empty` tests.

`include(CTest)` defaults `BUILD_TESTING` to `ON`. When enabled, the test
executables join the default build. To keep them available but build only the
application, use `cmake --build build --target inference`. To disable them in
that build directory, run `cmake -S . -B build -DBUILD_TESTING=OFF`.
Building test executables does not run them; `ctest` runs them separately.

# GPT-2 tokenizer comparison

The 35 English/ASCII cases in `tokenizer_reference.json` contain exact token IDs
generated by [OpenAI's official GPT-2 encoder](https://github.com/openai/gpt-2/blob/9b63575ef42771a015060c964af2c3da4cf7c8ab/src/encoder.py).
They cover empty input, sentences, case, contractions, punctuation, numbers,
letter/digit boundaries, underscores, repeated text, whitespace, and ASCII controls.
Only `encode` is tested; `decode` has no implementation yet.

From the repository root, with `vocab.json` and `merges.txt` in `models/gpt2`:

```sh
cmake -S . -B build-tests -DBUILD_TESTING=ON
cmake --build build-tests --target tokenizer_tests
ctest --test-dir build-tests -R tokenizer --output-on-failure
```

The C++ test compares every token ID, reports each failed input with its expected
and actual IDs (or exception), and exits unsuccessfully if any case fails.
Normal test runs need neither Python nor network access nor model weights.

To independently verify the reference using the unmodified official Python code,
install its `regex` dependency in your Python environment, then run:

```sh
python3 -m pip install regex
curl -fsSL https://raw.githubusercontent.com/openai/gpt-2/9b63575ef42771a015060c964af2c3da4cf7c8ab/src/encoder.py -o /tmp/gpt2-encoder.py
python3 tests/check_tokenizer_reference.py /tmp/gpt2-encoder.py
```

Add `--write` to regenerate the expected IDs after changing inputs. The fixture
records the source URL and SHA-256 hashes of the encoder, vocabulary, and merges;
verification checks these as well as the IDs. Use `--model-dir` to select another
directory containing the GPT-2 tokenizer files.

# QKV projection and causal attention numerical comparison

```sh
cmake -S . -B build-tests -DBUILD_TESTING=ON -DPython3_EXECUTABLE="$PWD/.venv/bin/python"
cmake --build build-tests --target model_numerics
ctest --test-dir build-tests -R '^model\.(qkv|causal_attention)_numpy_reference$' --output-on-failure
```

Requires NumPy. The six QKV cases and the combined projection/attention case also
require the local GPT-2 model/config/tokenizer files to construct `InferenceModel`.
They supply their own small deterministic inputs, weights, and biases, and set
the model's attention dimensions through the existing test-only friend. The
remaining ten attention/mask/softmax cases do not load a checkpoint.

The independent NumPy reference computes `X @ W + bias`, splits Q/K/V, reshapes
each to `[tokens, heads, head_dim]`, then transposes to `[heads, tokens, head_dim]`.
Attention computes `softmax(Q @ K.T / sqrt(head_dim) + mask) @ V`, with only
strictly future positions masked; the diagonal remains visible. This follows
the [scaled dot-product attention definition](https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.scaled_dot_product_attention.html)
with causal masking and no dropout. References use FP64 arithmetic on exactly
representable FP32 inputs; comparison uses `atol=1e-5, rtol=1e-5`.

Cases cover bias-only projection, one/multiple heads and tokens, nonsymmetric
keys, a single token, uniform causal prefix averages, head-dimension scaling,
large logits, a large future value, masking, and stable per-row softmax. The
runner serializes the actual Q/K/V after the call: Q must contain the attention
output in place with its original storage pointer, while K and V must remain
unchanged. Both the C++ input fixtures and NumPy reference use the documented
`[num_heads, tokens, head_dim]` layout; the NumPy function also updates Q in place
and returns nothing. Projection inputs, weights,
and biases must also remain unchanged. No exceptions or empty-tensor iteration
are expected. Each case runs in its own process and reports per-field numerical
errors, so a crash or an early failure does not hide other cases.

For a single case, or a separate group:

```sh
.venv/bin/python tests/check_attention_numerics.py build-tests/model_numerics --case qkv.multi_head
.venv/bin/python tests/check_attention_numerics.py build-tests/model_numerics --group attention
```

The latest normal run passes 6/6 QKV cases and 3/11 attention/pipeline/helper
cases (the mask and two softmax cases). The attention output cases still fail;
six terminate with shape-mismatch diagnostics and a segmentation fault.

# Layer norm numerical comparison

```sh
cmake --build build-tests --target model_numerics
ctest --test-dir build-tests -R '^model\.layer_norm_numpy_reference$' --output-on-failure
```

The dedicated group runs sixteen valid 2D `[tokens, width]` cases against NumPy
using population variance and `gamma * (x - mean) / sqrt(variance + epsilon) + bias`,
following [LayerNorm's definition](https://docs.pytorch.org/docs/2.15/generated/torch.nn.LayerNorm.html).
Requires NumPy and the local GPT-2 model files used by the existing runner. The
synthetic cases use the config epsilon; `epsilon_override` sets it to `0.25`
through the test-only friend so its sign and placement are checked explicitly.

Coverage includes fractional/integer means, learned scale and bias, independent
rows, constant and near-constant rows, zero gamma, width one, GPT-2 width, real
checkpoint affine weights, an offset view, a stepped view, and a transpose.
Result shape and every value are checked at `atol=1e-5, rtol=1e-5`; input, gamma,
and bias must remain unchanged. View inputs retain their strides and offsets and
are not copied into dense tensors before calling the model function. There are
no empty inputs or exception expectations. The full legacy model group retains
its rank-one/rank-three probes; the new group follows the function's 2D contract.

Latest results: 3/16 pass. Fractional centering is truncated through
`operator+(int)`, and the implementation subtracts epsilon from variance instead
of adding it. All input-preservation checks pass.

To run the Python group directly:

```sh
.venv/bin/python tests/check_model_numerics.py build-tests/model_numerics --group layer_norm
```

# Transformer block numerical comparison

```sh
cmake --build build-tests --target model_numerics
ctest --test-dir build-tests -R '^model\.transformer_block_numpy_reference$' --output-on-failure
```

Eight cases compare every output element with an independent NumPy FP64
reference using the local GPT-2 checkpoint. The function's contract is the
attention branch: first layer norm, QKV projection, scaled causal attention,
head merging, and output projection including its bias. Residual additions
and the MLP run separately in `predict_next` and are outside this test.

Cases cover one/multiple tokens, zero inputs, repeated rows, first/middle/last
layers, and changing only the last token to check that earlier outputs remain
unchanged. Input values and the six checkpoint tensors used by the function
must remain unchanged. No empty tensors or exception expectations are tested.
Comparison uses `abs(actual - reference) <= 5e-5 + 1e-5 * abs(reference)`.
The absolute allowance accounts for FP32 rounding across the combined stages,
especially cancellation near zero. NumPy's own FP32 pipeline also fails the
previous `atol=1e-5` bound against the FP64 last-layer reference. The standalone
QKV and attention tests retain `atol=1e-5, rtol=1e-5`; input and checkpoint
preservation remain exact checks.

Latest run: all 8 cases pass with the output-projection bias applied.

Run one case directly:

```sh
.venv/bin/python tests/check_transformer_numerics.py build-tests/model_numerics --case multiple_tokens
```

# MLP block numerical comparison

```sh
cmake --build build-tests --target model_numerics
ctest --test-dir build-tests -R '^model\.mlp_block_numpy_reference$' --output-on-failure
```

Eight cases compare `mlp_block` with NumPy FP64 using the GPT-2 checkpoint:
second layer norm, expansion projection with bias, tanh GELU approximation,
and output projection with bias. The residual addition in `predict_next` is
outside the function's contract. Cases cover one/multiple tokens, zero input,
constant/repeated rows, first/middle/last layers, and row independence.

Every output value and its shape are checked with `atol=5e-5, rtol=1e-5` to
allow compounded FP32 rounding. Input values and all six checkpoint tensors
used by the branch must remain unchanged; changing one row must leave other
rows exactly unchanged. No empty tensors or exception expectations are used.
The Python script also accepts `--case last_layer` and `--model-dir PATH`.

Latest run: all 8 MLP cases pass; all 8 transformer cases also pass after the
shared test-runner changes.

# Model numerical comparison

Compare learned GPT-2 positional embeddings (`wte[token] + wpe[position]`) and
last-axis layer norm against independent NumPy FP32 calculations. The reference
uses population variance and `gamma * (x - mean) / sqrt(variance + epsilon) + bias`.
It reads the local safetensors checkpoint directly, independently of the C++ loader.

Requires NumPy and the GPT-2 checkpoint/config/tokenizer files in `models/gpt2`:

```sh
cmake -S . -B build-tests -DBUILD_TESTING=ON -DPython3_EXECUTABLE="$PWD/.venv/bin/python"
cmake --build build-tests --target model_numerics
ctest --test-dir build-tests -R model.numpy_reference --output-on-failure
```

Alternatively, run `.venv/bin/python tests/check_model_numerics.py build-tests/model_numerics`
and optionally pass `--model-dir /path/to/gpt2`. Every case reports its maximum
absolute error and non-finite count; the tolerance is `atol=1e-5, rtol=1e-5`.
Cases cover single/repeated/mixed tokens, the context boundary, empty embeddings,
the first block's layer norm with real weights, fractional means, learned scale/bias,
constant and low-variance rows, width one, GPT-2 width, and rank-one/rank-three inputs.
Each case runs separately so a crash does not hide subsequent failures.
