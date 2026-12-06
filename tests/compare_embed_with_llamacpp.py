# SPDX-License-Identifier: Apache-2.0
"""Compares UAIRT's llama.cpp embedding with llama.cpp's own llama-embedding tool.

    python tests/compare_embed_with_llamacpp.py build/llm_embed build/libuairt_backend_llamacpp.so \
        build/llama.cpp/bin/llama-embedding model.gguf

Both are asked for the euclidean-normalized embedding of the same prompt; the two vectors must agree.
"""
import argparse
import json
import math
import subprocess
import sys

TEXTS = ["The capital of France is Paris.", "Xin chào, thế giới!"]
LAYERS = [0, 99]


def run(command):
    try:
        return subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()
    except subprocess.CalledProcessError as error:
        print(f"command failed with status {error.returncode}: {' '.join(command)}", file=sys.stderr)
        print(error.stderr, file=sys.stderr)
        sys.exit(1)


def parse_embedding(output):
    # llama-embedding prints one line that starts with "["; one prompt is "[...]", several become "[[...], ...]".
    for line in output.splitlines():
        line = line.strip()
        if line.startswith("["):
            values = json.loads(line)
            if values and isinstance(values[0], list):
                values = values[0]
            return [float(v) for v in values]
    raise ValueError("no embedding line found in llama-embedding output")


def normalized(values):
    norm = math.sqrt(sum(v * v for v in values))
    return [v / norm for v in values] if norm > 0 else list(values)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("llm_embed")
    parser.add_argument("plugin")
    parser.add_argument("llama_embedding")
    parser.add_argument("model")
    args = parser.parse_args()

    failed = False
    for text in TEXTS:
        for layers in LAYERS:
            ours = json.loads(run([args.llm_embed, args.plugin, "llamacpp", args.model, text,
                                   f"engine.n_gpu_layers={layers}"]))
            theirs = parse_embedding(run([args.llama_embedding, "-m", args.model, "-p", text,
                                          "--embd-output-format", "array", "--embd-normalize", "2",
                                          "-ngl", str(layers)]))
            if len(ours) != len(theirs):
                print(f"{text!r} ngl={layers}: dimension mismatch ours={len(ours)} theirs={len(theirs)}")
                failed = True
                continue
            max_diff = max(abs(a - b) for a, b in zip(ours, theirs))
            ok = max_diff <= 1e-4
            print(f"{text!r} ngl={layers}: dim={len(ours)} max_abs_diff={max_diff:.3e} {'OK' if ok else 'FAIL'}")
            failed = failed or not ok

    # normalize=False gives the raw vector; normalizing it here must reproduce the default vector.
    for layers in LAYERS:
        default = json.loads(run([args.llm_embed, args.plugin, "llamacpp", args.model, TEXTS[0],
                                  f"engine.n_gpu_layers={layers}"]))
        raw = json.loads(run([args.llm_embed, args.plugin, "llamacpp", args.model, TEXTS[0],
                              "normalize=false", f"engine.n_gpu_layers={layers}"]))
        if len(raw) != len(default):
            print(f"normalize=False ngl={layers}: dimension mismatch")
            failed = True
            continue
        max_diff = max(abs(a - b) for a, b in zip(normalized(raw), default))
        ok = max_diff <= 1e-5
        print(f"normalize=False self-check ngl={layers}: max_abs_diff={max_diff:.3e} {'OK' if ok else 'FAIL'}")
        failed = failed or not ok

    if failed:
        sys.exit(1)
    print("UAIRT llamacpp embeddings match llama-embedding")


if __name__ == "__main__":
    main()
