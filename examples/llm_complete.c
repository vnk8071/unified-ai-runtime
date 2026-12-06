/* SPDX-License-Identifier: Apache-2.0 */
/* usage: llm_complete <plugin> <llamacpp|ollama|lmstudio|sglang|openai|groq|openrouter|deepseek|mistral|anthropic|gemini|http://host:port> <model.gguf or model name> "<prompt>" [key=value ...] [engine.key=value ...] */
/* llamacpp loads the plugin libuairt_backend_llamacpp; the others need libuairt_backend_llmserver. */
/* The key=value pairs are options of uairt_model_complete: max_tokens, temperature, top_p, seed, system, image, audio, n_ctx. */
/* engine.key=value sets an engine option, for example engine.api_key_env=GATEWAY_TOKEN or engine.check_model=0 for llmserver, */
/* engine.n_gpu_layers=0, engine.device=CUDA0 or engine.mmproj=mmproj.gguf for llamacpp. */
#include <stdbool.h>
#include <stdio.h>
#include <string.h>

#include <uairt/uairt.h>

static int print_piece(const char* text, size_t len, void* user_data) {
  (void)user_data;
  fwrite(text, 1, len, stdout);
  fflush(stdout);
  return 0;
}

static bool is_provider(const char* name) {
  static const char* const kNames[] = {"openai",  "groq", "openrouter", "deepseek",
                                       "mistral", "anthropic", "gemini"};
  for (size_t i = 0; i < sizeof(kNames) / sizeof(kNames[0]); ++i) {
    if (strcmp(name, kNames[i]) == 0) {
      return true;
    }
  }
  return false;
}

int main(int argc, char** argv) {
  if (argc < 5) {
    fprintf(stderr, "usage: %s <plugin> <llamacpp|preset|provider|base url> <model> <prompt> [key=value ...] [engine.key=value ...]\n",
            argv[0]);
    return 2;
  }
  bool local = strcmp(argv[2], "llamacpp") == 0;
  const char* engine_key = NULL;
  if (!local) {
    if (strncmp(argv[2], "http", 4) == 0) {
      engine_key = "base_url";
    } else if (is_provider(argv[2])) {
      engine_key = "provider";
    } else {
      engine_key = "preset";
    }
  }
  uairt_option engine_options[8];
  size_t num_engine_options = 0;
  if (engine_key) {
    engine_options[num_engine_options++] = (uairt_option){engine_key, argv[2]};
  }
  uairt_option complete_options[16];
  size_t num_complete_options = 0;
  for (int i = 5; i < argc; ++i) {
    char* eq = strchr(argv[i], '=');
    if (!eq) {
      fprintf(stderr, "option '%s' is not key=value\n", argv[i]);
      return 2;
    }
    *eq = '\0';
    if (strncmp(argv[i], "engine.", 7) == 0) {
      if (num_engine_options >= sizeof(engine_options) / sizeof(engine_options[0])) {
        fprintf(stderr, "at most %zu engine.key=value options\n", sizeof(engine_options) / sizeof(engine_options[0]));
        return 2;
      }
      engine_options[num_engine_options++] = (uairt_option){argv[i] + 7, eq + 1};
    } else {
      if (num_complete_options >= sizeof(complete_options) / sizeof(complete_options[0])) {
        fprintf(stderr, "at most %zu key=value options\n", sizeof(complete_options) / sizeof(complete_options[0]));
        return 2;
      }
      complete_options[num_complete_options++] = (uairt_option){argv[i], eq + 1};
    }
  }
  uairt_engine* engine = NULL;
  uairt_model* model = NULL;
  uairt_model_source source = {.struct_size = sizeof(source), .path = argv[3]};
  uairt_status status = uairt_load_backend_library(argv[1]);
  if (status == UAIRT_OK) {
    status = uairt_engine_create(local ? "llamacpp" : "llmserver", engine_options, num_engine_options, &engine);
  }
  if (status == UAIRT_OK) {
    status = uairt_model_load(engine, &source, &model);
  }
  if (status == UAIRT_OK) {
    status = uairt_model_complete(model, argv[4], complete_options, num_complete_options, print_piece, NULL);
    putchar('\n');
  }
  if (status != UAIRT_OK) {
    fprintf(stderr, "error: %s\n", uairt_last_error());
  }
  uairt_model_destroy(model);
  uairt_engine_destroy(engine);
  return status == UAIRT_OK ? 0 : 1;
}
