/* SPDX-License-Identifier: Apache-2.0 */
/* usage: llm_embed <plugin> <llamacpp|preset|provider|base url> <model.gguf or model name> "<text>" [key=value ...] [engine.key=value ...] */
/* llamacpp loads the plugin libuairt_backend_llamacpp; the others need libuairt_backend_llmserver. */
/* The key=value pairs are options of uairt_model_embed: normalize, pooling. */
/* engine.key=value sets an engine option, for example engine.n_gpu_layers=0. */
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <uairt/uairt.h>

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
    fprintf(stderr, "usage: %s <plugin> <llamacpp|preset|provider|base url> <model> <text> [key=value ...] [engine.key=value ...]\n",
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
  uairt_option embed_options[16];
  size_t num_embed_options = 0;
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
      if (num_embed_options >= sizeof(embed_options) / sizeof(embed_options[0])) {
        fprintf(stderr, "at most %zu key=value options\n", sizeof(embed_options) / sizeof(embed_options[0]));
        return 2;
      }
      embed_options[num_embed_options++] = (uairt_option){argv[i], eq + 1};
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
  size_t dim = 0;
  if (status == UAIRT_OK) {
    status = uairt_model_embed(model, argv[4], embed_options, num_embed_options, NULL, 0, &dim);
    if (dim > 0) {
      status = UAIRT_OK; /* the size query is expected to fail with INVALID_ARGUMENT */
    }
  }
  float* vector = NULL;
  if (status == UAIRT_OK) {
    vector = malloc(dim * sizeof(*vector));
    if (!vector) {
      status = UAIRT_ERR_OUT_OF_MEMORY;
    }
  }
  if (status == UAIRT_OK) {
    status = uairt_model_embed(model, argv[4], embed_options, num_embed_options, vector, dim, &dim);
  }
  if (status == UAIRT_OK) {
    putchar('[');
    for (size_t i = 0; i < dim; ++i) {
      printf("%.7f", (double)vector[i]);
      if (i + 1 < dim) {
        putchar(',');
      }
    }
    putchar(']');
    putchar('\n');
  }
  if (status != UAIRT_OK) {
    fprintf(stderr, "error: %s\n", uairt_last_error());
  }
  free(vector);
  uairt_model_destroy(model);
  uairt_engine_destroy(engine);
  return status == UAIRT_OK ? 0 : 1;
}
