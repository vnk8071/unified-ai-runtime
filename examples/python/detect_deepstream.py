# SPDX-License-Identifier: Apache-2.0
"""Detections from a DeepStream nvinfer pipeline through the UAIRT DeepStream backend.

Runs one raw RGB frame (`W*H*3` uint8 bytes, no header) and prints one line per detection:
`class score x1 y1 x2 y2`, the class id and box in input pixels. Needs numpy only.

    python detect_deepstream.py <libuairt_backend_deepstream.so> <pgie.txt> <frame.rgb> <width> <height>

Set UAIRT_LIBRARY to libuairt.so (built with -DBUILD_SHARED_LIBS=ON) and put bindings/python on
PYTHONPATH.
"""
import sys

import numpy as np

import uairt


def main():
    if len(sys.argv) != 6:
        print(__doc__.strip(), file=sys.stderr)
        return 2
    plugin, config, image, width, height = sys.argv[1:]
    width, height = int(width), int(height)
    frame = np.fromfile(image, dtype=np.uint8)
    if frame.size != width * height * 3:
        print(f"{image}: {frame.size} bytes, expected {width * height * 3}", file=sys.stderr)
        return 2

    uairt.load_backend_library(plugin)
    with uairt.Engine("deepstream", width=width, height=height) as engine, \
            engine.load_model(config) as model:
        dets, count = model.run(frame.reshape(1, height, width, 3))
    for d in dets[: int(count[0])]:
        print(f"{int(d[5])} {d[4]:.3f} {d[0]:.1f} {d[1]:.1f} {d[2]:.1f} {d[3]:.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
