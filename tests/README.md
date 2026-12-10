# Tensor smoke test

```sh
cmake -S . -B build-tests -DBUILD_TESTING=ON
cmake --build build-tests --target tensor_tests
ctest --test-dir build-tests -L tensor_smoke --output-on-failure
```

The smoke group covers F32 allocation, indexing, iteration, arithmetic, shared
views, slicing, dense reshape, and the new copy/assignment behavior. Copy
construction makes an independent dense tensor, including from offset/stepped
views; assignment replaces metadata and shares storage. Cases also cover scalar
and leading-zero empty copies, assignment from a const source or temporary,
storage lifetime, reassignment, and self-assignment. Value checks inspect tensors
by reference so an implicit deep copy cannot hide view/iterator errors.
`get_raw<T>()` points to the tensor's first element, including its offset into
shared storage. View pointer checks include that offset; the matmul reference
uses the returned pointer directly without adding the offset again.

Run only the new copy/assignment cases:

```sh
ctest --test-dir build-tests -R '^tensor\.(copy_|assign_)' --output-on-failure
```

Run the dedicated move constructor and move assignment cases:

```sh
ctest --test-dir build-tests -R '^tensor\.move_' --output-on-failure
```

These check storage transfer without copying, shape/dtype/layout metadata,
offset and stepped views with shared parent writes, storage lifetime, and empty
tensors. Empty move cases check metadata only and never iterate or read values.
Dense and empty move cases pass. The two view move cases pass their pointer
checks but fail value checks because iteration applies the view offset twice:
once through `get_raw()` and again through `get_raw_index()`.

Use the sanitized build below
with `-L tensor_smoke` to check memory safety too. All tensor cases have a ten-second
timeout so broken iteration cannot hang the run.

All slice tests use an inclusive start and exclusive stop: `Slice{0, 2}` selects
indices zero and one. An omitted stop selects through the end. Explicit stops
past the axis length are clipped. `slice_stop_exclusive` checks `[:2]`, `[0:4:2]`,
and stops at or beyond the axis length; `stepped_slice_remainder` checks rounding
up when the step does not divide the selected range. Copy, move, reshape, nested,
and multi-axis fixtures use the same convention.

The smoke group has 38 cases; the full tensor suite has 51 cases.
`contiguous_slice` checks that full slices and consecutive full rows with a
nonzero offset remain contiguous and share storage. `stepped_slice` checks that
a slice with gaps remains noncontiguous.
Empty tensors are checked by shape and size without iterating or reading values.
Tests do not require exceptions;
failed checks print a message and exit unsuccessfully. The smoke group is a basic
functionality check, not full coverage of empty shapes or non-F32 copying.

# Tensor matmul

```sh
cmake --build build-tests --target tensor_tests
ctest --test-dir build-tests -R '^tensor\.matmul_' --output-on-failure
```

The ten cases cover contiguous F32 matrices only: square and rectangular products,
single-row/column outputs, negative and fractional values, sizes crossing the
four-row and 128-column block boundaries, and contiguous slices on either or both
inputs. Slice cases use exclusive stops and nonzero offsets, including a nested
slice. Each case compares against independent double-precision dot products with
`atol=1e-5, rtol=1e-5`, checks result layout and independent storage, and verifies
that input shapes and values are unchanged. There are no exception expectations,
empty inputs, noncontiguous inputs, or broadcasting cases.

For memory checks, build `tensor_tests` in the sanitized build below and use the
same `-R '^tensor\.matmul_'` filter with `UBSAN_OPTIONS=halt_on_error=1`.

All ten matmul cases pass in normal and ASan/UBSan builds with the current kernel
and the reference using offset-adjusted `get_raw()` pointers directly.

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
