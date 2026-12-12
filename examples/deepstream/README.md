<!-- SPDX-License-Identifier: Apache-2.0 -->
# DeepStream example (YOLOX-S)

Working files for the [DeepStream backend](../../docs/backends/deepstream.md) run:

- `pgie_yolox.txt`: an nvinfer config, the model file the backend loads.
- `yolox_parser.cpp`: the custom bbox parser for the raw YOLOX head.

Build the parser (in the DeepStream container, which also needs `cuda-cudart-dev-13-2` and
`cuda-crt-13-2` from apt for `nvdsinfer_custom_impl.h`):

```bash
g++ -shared -fPIC -O2 -I$DEEPSTREAM_ROOT/sources/includes -I/usr/local/cuda/include \
  yolox_parser.cpp -o libyolox_parser.so
```

Put `yolox_s.onnx` (YOLOX-S, 640x640, raw head) and `coco80.txt` (one class name per line, you bring
them) next to `pgie_yolox.txt` and the built `libyolox_parser.so`. Then run one raw RGB frame:

```bash
build/run_model --option width=1280 --option height=960 --repeat 50 \
  build/libuairt_backend_deepstream.so deepstream pgie_yolox.txt out frame.rgb
```

`frame.rgb` is `H x W x 3` uint8 bytes. The first load builds the TensorRT engine and can take tens of
seconds; `model-engine-file` points at the engine nvinfer writes next to the ONNX, so later loads skip
the build.

An nvinfer config names a shared library in `custom-lib-path` that nvinfer loads and calls inside your
process, so treat a config like code: load only configs (and parser libraries) you trust.
