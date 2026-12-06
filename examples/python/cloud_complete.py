# SPDX-License-Identifier: Apache-2.0
"""Streams an answer from a cloud model through the llmserver backend, with images and audio if asked.

    usage: cloud_complete.py <plugin> <provider or base_url> <model> "<prompt>"
           [--image FILE_OR_URL]... [--audio FILE]... [--key-env VAR] [--system TEXT] [--max-tokens N] [--temperature T]
           [--no-model-check]

    GEMINI_API_KEY=... python examples/python/cloud_complete.py build-shared/libuairt_backend_llmserver.so gemini gemini-2.5-flash "Name three colors."
    python examples/python/cloud_complete.py build-shared/libuairt_backend_llmserver.so gemini gemini-2.5-flash "What is in this picture?" --image cat.jpg
    python examples/python/cloud_complete.py build-shared/libuairt_backend_llmserver.so https://gateway.example.com/v1 auto "Hello" --key-env GATEWAY_TOKEN

The key is never taken from the command line: with a provider, the provider's own variable is used (GEMINI_API_KEY,
OPENAI_API_KEY, ...), or the variable named by --key-env. The same uairt.Engine / model.complete calls run on-device models too.
The library is found as in the other Python examples:

    PYTHONPATH=bindings/python UAIRT_LIBRARY=build-shared/libuairt.dylib python examples/python/cloud_complete.py ...
"""
import argparse
import sys

import uairt


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("plugin", help="path to libuairt_backend_llmserver.so")
    parser.add_argument("provider", help="a provider name (openai, gemini, ...) or an http(s) base_url")
    parser.add_argument("model")
    parser.add_argument("prompt")
    parser.add_argument("--image", action="append", default=[], metavar="FILE_OR_URL",
                        help="a local image file, an http(s) URL or a data:image URI; repeat for several")
    parser.add_argument("--audio", action="append", default=[], metavar="FILE", help="a .wav or .mp3 file; repeat for several")
    parser.add_argument("--key-env", metavar="VAR", help="the environment variable that holds the key")
    parser.add_argument("--system", help="a system message")
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--no-model-check", action="store_true", help="do not ask the server's model list for the name")
    args = parser.parse_args()

    try:
        if "llmserver" not in uairt.backends():
            uairt.load_backend_library(args.plugin)
        target = "base_url" if args.provider.startswith(("http://", "https://")) else "provider"
        server = {target: args.provider}
        if args.key_env:
            server["api_key_env"] = args.key_env
        if args.no_model_check:
            server["check_model"] = 0
        options = {}
        if args.image:
            options["image"] = args.image
        if args.audio:
            options["audio"] = args.audio
        if args.system:
            options["system"] = args.system
        if args.max_tokens is not None:
            options["max_tokens"] = args.max_tokens
        if args.temperature is not None:
            options["temperature"] = args.temperature
        with uairt.Engine("llmserver", **server) as engine, engine.load_model(args.model) as model:
            model.complete(args.prompt, options, on_text=lambda piece: print(piece, end="", flush=True))
        print()
        return 0
    except uairt.UairtError as error:
        print(f"error: {error.message}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
