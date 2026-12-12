<!-- SPDX-License-Identifier: Apache-2.0 -->
# C API reference

Header: `#include <uairt/uairt.h>`. Plain C11, usable from C++ (`extern "C"`).

## Lifecycle

```
uairt_load_backend_library(plugin)      once per backend plugin (not needed for built-ins)
  uairt_engine_create(name, options)    one engine per backend configuration
    uairt_model_load(source)            one model per artifact
      uairt_buffer_alloc(...)           optional zero-copy buffers
      uairt_model_run(...)              as often as needed
    uairt_model_destroy
    uairt_buffer_free
  uairt_engine_destroy
```

Destroy models before freeing the buffers they ran with, and free buffers before the
engine that allocated them. Destroy every model before its engine.

## Status codes

Every function that can fail returns `uairt_status`. `uairt_status_string()` gives a short
name; `uairt_last_error()` gives a detailed message.

| Code | Meaning |
|---|---|
| `UAIRT_OK` | success |
| `UAIRT_ERR_INVALID_ARGUMENT` | bad argument, shape or buffer size mismatch, unknown option |
| `UAIRT_ERR_NOT_FOUND` | no backend with that name |
| `UAIRT_ERR_UNSUPPORTED` | the backend does not support this model or feature |
| `UAIRT_ERR_BACKEND_UNAVAILABLE` | the vendor runtime could not be loaded |
| `UAIRT_ERR_INCOMPATIBLE_MODEL` | the artifact is invalid or does not match this device or SDK |
| `UAIRT_ERR_OUT_OF_MEMORY` | allocation failed |
| `UAIRT_ERR_RUNTIME` | the backend failed while running |
| `UAIRT_ERR_VERSION_MISMATCH` | ABI or vendor API version mismatch |
| `UAIRT_ERR_IO` | a file could not be opened or read |

`uairt_last_error()` is thread-local and valid until the next UAIRT call on the same
thread. Do not free the returned pointer.

## Types

### `uairt_tensor`

Describes a model input or output (`data == NULL`) and binds a buffer to it.

| Field | Meaning |
|---|---|
| `struct_size` | set by `uairt_tensor_init`; keep it when copying |
| `dtype` | `UAIRT_DTYPE_FLOAT32`, `FLOAT16`, `BFLOAT16`, `INT8`, `UINT8`, `INT16`, `UINT16`, `INT32`, `INT64`, `BOOL` |
| `rank`, `dims[UAIRT_MAX_RANK]` | shape; static shapes only in this version |
| `quant_scale`, `quant_zero_point` | per-tensor quantization of the stored values; `0` when not quantized. Real value = `(q - zero_point) * scale` |
| `domain` | `UAIRT_MEM_HOST`, `UAIRT_MEM_DMABUF` or `UAIRT_MEM_PINNED` |
| `data`, `dmabuf_fd`, `nbytes` | the buffer; `nbytes` must cover the whole tensor |
| `name` | set by `uairt_model_input_info` / `uairt_model_output_info`; owned by the model |

### `uairt_model_source`

`{ struct_size, path, data, size, format }`. Set exactly one of `path` or (`data`,
`size`). `format` is an optional hint; backends also infer it from the file extension.

### `uairt_option`

`{ key, value }`, both strings. Options are validated by the backend; unknown options
return `UAIRT_ERR_INVALID_ARGUMENT`.

## Functions

| Function | Notes |
|---|---|
| `uairt_version_string()` | same as `UAIRT_VERSION_STRING` in the header |
| `uairt_status_string(status)`, `uairt_last_error()` | see above |
| `uairt_dtype_size(dtype)` | bytes per element, `0` for unknown |
| `uairt_tensor_init(t)` | zero a tensor, set `struct_size`, host domain, `dmabuf_fd = -1` |
| `uairt_tensor_num_elements(t)` | `-1` if the shape is invalid |
| `uairt_backend_count()`, `uairt_backend_name(i)` | registered backends |
| `uairt_load_backend_library(path)` | `dlopen` a plugin and register it; plugins stay loaded for the process lifetime. Plugins are opened `RTLD_LOCAL`, unless one exports `uairt_backend_global_symbols` to opt in to `RTLD_GLOBAL`. On Windows it uses `LoadLibrary` and the opt-in is ignored. |
| `uairt_engine_create(name, options, n, &engine)` | |
| `uairt_model_load(engine, &source, &model)` | |
| `uairt_model_num_inputs/outputs(model)` | |
| `uairt_model_input_info/output_info(model, i, &tensor)` | fills dtype, shape, quantization and name |
| `uairt_buffer_alloc(engine, nbytes, domain, &buffer)` | `DMABUF` and `PINNED` need backend support (`PINNED`: TensorRT), otherwise `UAIRT_ERR_UNSUPPORTED` |
| `uairt_buffer_data/fd/size(buffer)`, `uairt_tensor_use_buffer(&t, buffer)` | bind a buffer to a tensor |
| `uairt_model_run(model, inputs, n_in, outputs, n_out)` | blocking. Counts, dtypes, shapes, buffer sizes and memory domains are checked first |
| `*_destroy`, `uairt_buffer_free` | accept `NULL` |

Outputs are allocated by the caller, sized from `uairt_model_output_info`.

## Threading

The backend registry is protected by a lock, but multi-threaded use has not been
stress-tested. A model must not be run concurrently from several threads; use one model
per thread. Engines, models and buffers are not otherwise synchronised. This is a
conservative contract: individual backends may allow more, but the API does not promise it.

## Ordering of inputs and outputs

Backends report inputs and outputs in the order the model defines them. CoreML has no
such order, so its inputs and outputs are sorted by name.

## Backends and options

| Backend | Name | Models | Options | Memory domains |
|---|---|---|---|---|
| Reference (tests only) | `reference` | none (fixed float32 [1,4] copy) | none | host |
| ONNX Runtime | `onnxruntime` | `.onnx` (path or memory), static shapes | `intra_op_threads`, `execution_provider` (`cpu`, `cuda`, `tensorrt`, `webgpu` (alias of `WebGPU`, needs a build that has it), or any provider name the ONNX Runtime build has, such as `CoreML`; the GPU ones need a GPU build), `log_level`, `cpu_fallback` (`0` fails the load if any node would run on ONNX Runtime's CPU provider), `ep_library` + `ep_name` (a plugin execution provider; CPU stays the fallback), `ep_device` (`auto` (default), `cpu`, `gpu`, `npu`; picks the plugin's device when it offers more than one, and `auto` prefers an NPU), `ep_option.<key>` (passed to the CUDA, TensorRT, named or plugin provider) | host |
| QNN | `qnn` | `.dlc`, context binary `.bin` (one graph; others via `graph_name`) | `backend_library`*, `system_library`* (or `device` instead: `cpu`, `gpu`, `npu`, with `sdk_root` or `QNN_SDK_ROOT`, `target`, `hexagon_arch`, default `v73`), `graph_name`, `adsp_library_path`, `htp_performance_mode` (`default`, `burst`, `high_performance`, `balanced`, `power_saver`; HTP only), `cache_dir` and `cache_write` (compiled-context cache for `.dlc` on HTP; writes default to on, but off on Windows) | host, DMABUF (HTP) |
| TFLite | `tflite` | `.tflite` (path or memory), static shapes; optional QNN delegate (HTP) | `num_threads`, `delegate` (`none`, `qnn`), and with `qnn`: `delegate_library`*, `backend_library`*, `skel_dir`, `htp_performance_mode` (`default`, `burst`, `high_performance`, `sustained`, `balanced`, `power_saver`), `htp_precision` (`quantized`, `fp16`), `adsp_library_path` | host |
| OpenVINO | `openvino` | OpenVINO IR `.xml`, `.onnx`, or a directory with one `.xml` (path only), static shapes | `device` (`CPU`, `GPU`, `NPU`, `AUTO`, ...), `performance_hint`, `num_threads`, `cache_dir` | host |
| NCNN | `ncnn` | `.param` + `.bin` or a directory with one (path only), float32, static shapes | `input_shapes` (required), `device` (`cpu`, `vulkan`), `vulkan_device`, `fp16`, `num_threads` | host |
| MNN | `mnn` | `.mnn` from a path or memory, static shapes; tensors numbered by name | `device` (`cpu`, `metal`, `opencl`, `vulkan`, `cuda`), `num_threads`, `precision` (`normal`, `high`, `low`, `bf16`), `input_shapes` (only for dynamic or resized inputs) | host |
| Paddle Lite | `paddlelite` | `.nb` from a path or memory, float32, static shapes; inputs and outputs in the model's order | `input_shapes` (required), `num_threads`, `power_mode`, `precision` | host |
| whisper.cpp | `whispercpp` | ggml `.bin` Whisper model (path only); input float32 `[n_samples]` audio, outputs uint8 `[max_text_bytes]` text and int32 `[1]` length | `n_samples`, `max_text_bytes`, `language`, `translate`, `num_threads`, `use_gpu`, `gpu_device`, `flash_attn` | host |
| ExecuTorch | `executorch` | `.pte` (path only), tensor I/O, static shapes, contiguous | `method` (default `forward`), `num_threads` | host |
| TensorRT | `tensorrt` | serialized engine `.engine` / `.plan` (ultralytics exports load as is), static shapes | `device` (CUDA device index) | host, pinned |
| DeepStream | `deepstream` | an nvinfer config `.txt` (path only), Linux only; one uint8 `[1,H,W,3]` image in, float32 detections and an int32 count out | `width`*, `height`*, `max_detections`, `gpu`, `format` (`rgb`, `bgr`) | host |
| CoreML | `coreml` | `.mlmodelc`, `.mlpackage`, `.mlmodel` (path only), multi-array I/O and fixed-size image inputs (uint8 `[1,H,W,C]`), static shapes | `compute_units`: `all`, `cpu_only`, `cpu_and_gpu`, `cpu_and_ne` | host |
| llama.cpp | `llamacpp` | `.gguf` (path only), session API and text completion instead of `run` | `n_gpu_layers`, `device` (a llama.cpp device name such as `CUDA0`, `Vulkan0`, `GPUOpenCL` or `HTP0`; an unknown name fails at model load) | host |
| Transformers.js | `transformersjs` | a Transformers.js model directory (`path` only), static shapes, float32/int64/int32/int8/uint8/bool, POSIX | `package_dir`, `node`, `worker`, `device` (`cpu`, `webgpu`), `dtype`, `input_shapes` | host |
| LLM server | `llmserver` | a model name on a running Ollama, LM Studio or SGLang server (`path` only), text API instead of `run` | `preset` or `base_url` (one required), `api_key`, `timeout_s` | host |
| LLM server | `llmserver` | a model name on a running Ollama, LM Studio or SGLang server (`path` only), text API instead of `run` | `preset` or `base_url` (one required), `api_key`, `timeout_s` | host |

\* required. Backends other than `reference` are separate plugins: load
`libuairt_backend_<name>` with `uairt_load_backend_library` first.

## Tested configurations

These are what the author ran, not a support matrix. Every row is a real model on the named hardware ("backend verified");
the core, loader and bindings are separately covered by `ctest` with the reference backend ("core verified"), which the table
rows for the reference backend list by platform.

| Backend | Where | SDK / runtime |
|---|---|---|
| reference, core | macOS arm64, Linux aarch64 (Ubuntu 20.04) | Apple clang 21, GCC 9.4 (Ubuntu 20.04) |
| ONNX Runtime | macOS arm64 | ONNX Runtime 1.24.4 |
| ONNX Runtime + MLX execution provider | macOS 26.6 on an Apple M5 | ONNX Runtime 1.29.1, onnxruntime-ep-mlx 0.29.6 |
| QNN CPU, HTP | Qualcomm QCS6490 (Hexagon v68), Ubuntu 20.04 aarch64 | QAIRT 2.46.0.260424 |
| QNN CPU, HTP | Qualcomm QCS8550 (kalama, soc_id 603, Hexagon v73), Qualcomm Linux LE.PRODUCT.2.1, glibc 2.35 | QAIRT 2.46.0.260424 |
| TFLite, CPU kernels | Qualcomm QCS6490, Ubuntu 20.04 aarch64 | TFLite 2.16.1 built on the device |
| CoreML | macOS 26.6 on an Apple M5 | Xcode with the macOS 27.0 SDK, coremltools 9.0 |
| core, reference, C++, Python and Rust bindings | Windows 11 ARM64 (Snapdragon X Elite) | Visual Studio 2022, ARM64 Python 3.11, Rust 1.96 |
| QNN CPU, HTP (NPU) | Windows 11 ARM64, Snapdragon X Elite (Hexagon v73) | QAIRT 2.45.0.260326; outputs bit-identical to `qnn-net-run` |
| ONNX Runtime CUDA provider | Ubuntu 24.04 x86_64, NVIDIA GTX 1650 (compute 7.5), driver 580.178 | ONNX Runtime 1.30.0 GPU (CUDA 12), CUDA 12.8, cuDNN 9; a yolov8n model, 10.0 ms against 59.9 ms on the CPU, same detections. The `tensorrt` provider also ran it (8.1 ms, TensorRT 10.9.0.34 with its ONNX parser) |
| OpenVINO CPU (x64 under emulation) | Windows 11 ARM64, Snapdragon X Elite, an x64 build | OpenVINO 2026.4.1 x64 wheel; the same yolov8n model, bit-identical to OpenVINO's Python API, about 212 ms sustained (emulated) |
| OpenVINO CPU | Ubuntu 24.04 x86_64, Intel Core i9-9900K | OpenVINO 2026.4.1; a yolov8n IR model, bit-identical to OpenVINO's Python API |
| NCNN CPU, Vulkan | Windows 11 ARM64, Snapdragon X Elite CPU and Adreno X1-85 GPU (Vulkan 1.3) | NCNN master built natively with Visual Studio, Release; the same yolov8n model, 28 ms on the CPU and 22 to 26 ms on the GPU, same detections |
| NCNN CPU, Vulkan | Ubuntu 24.04 x86_64, i9-9900K and NVIDIA GTX 1650 (Vulkan 1.4) | NCNN master built with `NCNN_VULKAN=ON`; a yolov8n model, 79 ms on the CPU and 21.9 ms on the GPU |
| TensorRT | Ubuntu 24.04 x86_64, NVIDIA GTX 1650 (compute 7.5), driver 580.178; built and error-path tested also on an RTX 2060 | TensorRT 10.9.0.34, CUDA 12.8; a yolov8n engine, outputs bit-identical to TensorRT's Python API |
| TensorRT | Google Colab VM, NVIDIA Tesla T4 (compute 7.5), driver 580.82.07, Python 3.13 | TensorRT 10.9.0.34 from pip (CUDA 12 build) with the CUDA 13.0 toolkit; a ResNet-18 engine, FP32 within 1.5e-6 and FP16 within 2.6e-3 of PyTorch, 1.79 ms and 0.76 ms per run |
| DeepStream | Windows 11 + WSL2 x86_64, NVIDIA RTX 5060 Ti 16 GB (driver 610.88), Docker inside a WSL distro | DeepStream 9.1 (`nvcr.io/nvidia/deepstream:9.1-samples-multiarch`); a YOLOX-S ONNX model (640x640, FP16 engine, `examples/deepstream/yolox_parser.cpp`); all 294 `deepstream-app` boxes matched on an 80-frame 1280x960 clip (IoU mean 0.994), 3.97 ms median per run |
| whispercpp, CPU and Metal | macOS 26.6.2 on an Apple M5 | whisper.cpp 1.9.5-dev (commit 0c7be69) built shared; `ggml-tiny.en.bin`, an 11 s clip; transcript equal to `whisper-cli`. 116 ms per run on the CPU, 54 ms on Metal |
| ExecuTorch, portable kernels and XNNPACK delegate | macOS 26.6.2 on an Apple M5 | ExecuTorch 1.6.0 built from source (commit b172a36), CPU only; a small synthetic conv net, outputs equal to ExecuTorch's Python runtime. Not a real model |
| llamacpp, Metal and CPU | macOS on an Apple M5 | llama.cpp at the pinned submodule commit; Llama 3.2 1B Q4, greedy output identical to llama.cpp's `llama-completion` |
| llamacpp, CUDA, Vulkan and CPU | Ubuntu 24.04 x86_64, NVIDIA RTX 3060 Laptop 12 GB, driver 580.95, CUDA 12.8 | same pinned llama.cpp; Qwen3-0.6B Q8_0 and Qwen3-14B Q4_K_M; `ctest` 10 of 10 on each build; 0.6B about 251 (CUDA), 280 (Vulkan) and 31 (CPU) tokens/s; the Python `AutoModel` ran both |
| llamacpp, OpenCL, Hexagon NPU (`HTP0`) and CPU | Windows 11 ARM64, Snapdragon X Elite (Adreno X1-85, Hexagon v73, test signing on) | same pinned llama.cpp; Qwen3-0.6B Q8_0 and Qwen3-4B Q4_K_M; `ctest` passes on the OpenCL and the Hexagon builds; 0.6B about 68 (OpenCL) and 48 (`HTP0`) tokens/s; `HTP0` output equals the CPU's on two of three prompts |

Not tested: Paddle Lite on Android and Linux and its GPU and NPU delegates, MNN on Android (cross-compiled, not run) and its OpenCL, Vulkan and CUDA backends, OpenVINO's GPU and NPU devices (no Intel GPU or NPU was available), NCNN on macOS or Android, iOS, other Snapdragon parts, the TFLite backend's QNN delegate path (see
`docs/design.md`), the ONNX Runtime backend on Windows (it compiles; no matching runtime was available), the TFLite
backend on Windows (ported, not compiled), and TensorRT with dynamic shapes or on GPUs other than the GTX 1650, the RTX 2060 (build and error paths only) and the Colab T4. The llamacpp backend was not run on Linux ARM, with Vulkan on the Adreno GPU,
or with a CUDA GPU other than the RTX 3060.

## ABI stability

Version 0.x makes no ABI promise. From 1.0, public structs only grow at the end and
carry `struct_size`, functions are not removed or changed, and the backend plugin ABI
(`UAIRT_BACKEND_ABI_VERSION`) changes only with a major version.

## Sessions (language models)

`uairt_model_vocab_size`, `uairt_model_tokenize`, `uairt_model_detokenize` and `uairt_session_*` (create, append,
logits, position, reset, destroy) are in `uairt/uairt.h`. They work on models whose backend has a session table
(`llamacpp`) and return `UAIRT_ERR_UNSUPPORTED` for the others. A too-small buffer returns
`UAIRT_ERR_INVALID_ARGUMENT` with the size needed in the out count. Backends provide the table through the optional
`session` field at the end of `uairt_backend_api` (see `uairt/uairt_backend.h`).

`uairt_model_is_end_of_generation(model, token, &is_end)` says whether a token ends a generation (end of text, end of turn). It is an
optional entry appended to the session table, so a plugin built earlier still loads and gets `UAIRT_ERR_UNSUPPORTED`; `llamacpp`
answers with `llama_vocab_is_eog`. A token outside the vocabulary is not an end.

## Generation (`uairt/uairt_llm.h`, `libuairt_llm`)

A separate library on top of the session calls, not part of the core ABI. `uairt_llm_sample` draws one token from logits
(greedy at temperature 0; otherwise temperature, `top_k`, `top_p` and a seeded random state `uairt_rng`), and
`uairt_llm_generate` runs the whole loop: tokenize the prompt, append it to a session, sample, stop on `max_tokens`, a stop token or a
callback that returns non-zero, and stream UTF-8 text to the callback with the bytes of a split character held back until it is complete
(a truncated character at the end becomes U+FFFD). Pass a session to continue an earlier conversation, or `NULL` for a fresh one.
Backend errors, such as a prompt longer than the context, are returned as they are, after the text already delivered. Greedy output is
identical to llama.cpp's own (`llamacpp_vs_llama_completion`), including where it stops: generation ends, without emitting the token, when the model
draws a token that ends a generation (`ignore_end_of_generation` turns that off) or one of `stop_tokens`. The one visible difference: when `max_tokens` cuts a multi-byte character in half, llama.cpp prints the partial bytes and this prints U+FFFD. The same seed gives the same tokens on the same logits, but this sampler's
random numbers are its own (splitmix64), so sampled text does not match another library's for the same seed. See `examples/llm_stream.c`.

## Text completion (language model servers)

`uairt_model_complete(model, prompt, options, num_options, callback, user_data)` sends one prompt and calls `callback` with each
piece of generated text as it arrives; a non-zero return stops the generation and the call still returns `UAIRT_OK`. It works on
models whose backend has a text table (`llmserver`, `llamacpp`) and returns `UAIRT_ERR_UNSUPPORTED` for the others. The options are the
backend's (`max_tokens`, `temperature`, `top_p`, `seed`, `system` for `llmserver` and `llamacpp`); an unknown key is `UAIRT_ERR_INVALID_ARGUMENT`.
Backends provide the table through the optional `text` field at the end of `uairt_backend_api`, after `session`.

## Run timing

`uairt_model_run_stats(model, &stats)` (set `stats.struct_size = sizeof(stats)`) returns, for the successful `uairt_model_run`
calls since the model was created or `uairt_model_reset_run_stats` was called: `runs`, `last_ns`, `total_ns`, `min_ns` and
`max_ns`. The core measures them with a monotonic clock around the backend's own run call, so the figure is host wall-clock time:
it includes the copies the backend makes and the wait for the NPU or GPU, and excludes the core's argument checks and any time
before or after the call. It is not device time and it is not power; no backend reports either. Runs the core rejects, and failed
runs, are not counted. Use the calls under the same rule as `uairt_model_run` (not while another thread runs the model). Python:
`model.run_stats()` (a `RunStats` with `runs`, `last_ns`, `total_ns`, `min_ns`, `max_ns`, `mean_ms`) and `model.reset_run_stats()`.
The text calls and sessions are not timed.
