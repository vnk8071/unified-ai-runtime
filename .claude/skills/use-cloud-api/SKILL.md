---
name: use-cloud-api
description: >-
  Call a cloud language or multimodal model (OpenAI, Gemini, Anthropic, Groq, OpenRouter, DeepSeek, Mistral, or a self-hosted
  OpenAI-compatible gateway) through UAIRT's llmserver backend with the same uairt_model_complete call as on-device models,
  including images and audio. Use when the user wants a cloud model, an API key set up, a vision or audio-input model, a
  gateway, or to compare a cloud answer with a local one.
---

# Cloud and multimodal models through UAIRT

Read `docs/backends/llmserver.md`. Build with `-DUAIRT_BUILD_LLMSERVER=ON` (needs libcurl). Engine `llmserver` takes
`provider=<name>` or `base_url=<root>` (with or without a trailing `/v1`; `base_url` overrides the provider URL, for a
proxy or gateway). `preset` and `provider` are exclusive; give a preset, a provider or a base_url.

- **Keys.** Never put a key in code, a command line, a prompt or a chat message, and never type one for the user. The
  provider's variable is used by default: openai `OPENAI_API_KEY`, groq `GROQ_API_KEY`, openrouter `OPENROUTER_API_KEY`,
  deepseek `DEEPSEEK_API_KEY`, mistral `MISTRAL_API_KEY`, anthropic `ANTHROPIC_API_KEY`, gemini `GEMINI_API_KEY`; or set
  `api_key_env=VAR`. Ask the user to put the key in a file only they can read (e.g. `~/.config/uairt/<provider>.env`,
  mode 600, written with `read -s`), source it, and check it is set (`[ -n "${GEMINI_API_KEY:-}" ]`) without printing it.
  A key over `http://` is refused unless the host is loopback; credentials in a URL are refused.
- **Cost and privacy.** Every request leaves the machine and is billed by the provider. Say so before running, keep test
  requests few and short (`max_tokens`), and never send the user's private files to a cloud model without asking.
- **Model names** are the provider's own. Google lists `models/<name>`; `<name>` still matches. `check_model=0` skips the
  model-list request when a provider has no list (the default for `anthropic`).
- **Images and audio.** Completion options `image` (a `.png`, `.jpg`, `.jpeg`, `.webp` or `.gif` file, an https URL or a
  `data:image/...;base64,` URI) and `audio` (a `.wav` or `.mp3` file), repeatable; in Python a list sends several. The model
  must accept that input; the output is text. A gateway in between must forward content parts, and some reduce messages to
  text: if an image seems ignored, compare with a direct provider call.
- **Errors.** `UAIRT_ERR_NOT_FOUND`: unknown model. `UAIRT_ERR_INVALID_ARGUMENT`: bad request or bad key (400/401; the
  provider's message is in `uairt_last_error()`). `UAIRT_ERR_RUNTIME`: 408, 429 or 5xx, retry later. `UAIRT_ERR_IO`: the
  server cannot be reached.
- **Run it.** `build/llm_complete build/libuairt_backend_llmserver.so gemini gemini-2.5-flash "Name three colors."
  max_tokens=64`, with `engine.api_key_env=VAR` when the key is not in the provider's variable and `image=cat.jpg`
  (repeatable) for media; or `examples/python/cloud_complete.py`, which streams and takes `--image` / `--audio`.
- **Verify** like any llmserver run. Send the same request directly with `curl` (same parameters, `temperature=0`): a
  text-only prompt must give the same text. For media, check that a prompt without the media gives a different answer, which
  proves the media arrived. Report it as a cloud run, not an on-device run, and name what was not verified. Verified so far:
  Google AI Studio (`gemini-2.5-flash`); the other providers are untested (see the llmserver page).
