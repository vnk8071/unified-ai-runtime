# SPDX-License-Identifier: Apache-2.0
"""Compares UAIRT's llama.cpp vision answer with llama.cpp's own llama-mtmd-cli tool.

    python tests/compare_vision_with_llamacpp.py build/llm_complete build/libuairt_backend_llamacpp.so \
        build/llama.cpp/bin/llama-mtmd-cli model.gguf mmproj.gguf image.jpeg

Both are asked to describe the same image greedily (temperature 0); the answers must match.
"""
import argparse
import subprocess
import sys

PROMPT = "Describe this image in one sentence."


def run(command):
    try:
        return subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()
    except subprocess.CalledProcessError as error:
        print(f"command failed with status {error.returncode}: {' '.join(command)}", file=sys.stderr)
        print(error.stderr, file=sys.stderr)
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("llm_complete")
    parser.add_argument("plugin")
    parser.add_argument("llama_mtmd_cli")
    parser.add_argument("model")
    parser.add_argument("mmproj")
    parser.add_argument("image")
    args = parser.parse_args()

    ours = run([args.llm_complete, args.plugin, "llamacpp", args.model, PROMPT,
                f"image={args.image}", "max_tokens=40", "temperature=0",
                f"engine.mmproj={args.mmproj}", "engine.n_gpu_layers=99"])

    theirs = run([args.llama_mtmd_cli, "-m", args.model, "--mmproj", args.mmproj, "--image", args.image,
                  "-p", PROMPT, "-n", "40", "--temp", "0", "-ngl", "99", "--no-jinja"])

    same = ours == theirs
    print(f"vision: {'identical' if same else 'DIFFERENT'}")
    print(f"  uairt:      {ours!r}")
    print(f"  llama-mtmd: {theirs!r}")
    if not same:
        sys.exit(1)

    # Without the image the answer must differ, otherwise the model never saw the picture.
    text_only = run([args.llm_complete, args.plugin, "llamacpp", args.model, PROMPT,
                     "max_tokens=40", "temperature=0",
                     f"engine.mmproj={args.mmproj}", "engine.n_gpu_layers=99"])
    if text_only == ours:
        print("the answer without the image is the same as with it")
        sys.exit(1)
    print("UAIRT llamacpp vision matches llama-mtmd-cli")


if __name__ == "__main__":
    main()
