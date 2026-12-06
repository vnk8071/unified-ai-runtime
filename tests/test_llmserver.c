/* SPDX-License-Identifier: Apache-2.0 */
/* usage: test_llmserver <plugin> <reference plugin or -> <url> <keyed url> <url ending in /v1> <fixture dir> */
#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include <uairt/uairt.h>

static int g_failures;

#define CHECK(cond)                                                                \
  do {                                                                             \
    if (!(cond)) {                                                                 \
      fprintf(stderr, "%s:%d: CHECK failed: %s (%s)\n", __FILE__, __LINE__, #cond, \
              uairt_last_error());                                                 \
      ++g_failures;                                                                \
    }                                                                              \
  } while (0)

typedef struct {
  char text[4096];
  size_t pieces;
  size_t stop_after; /* 0: never */
} collector_t;

static int collect(const char* text, size_t len, void* user_data) {
  collector_t* c = user_data;
  if (c->pieces == 0) {
    c->text[0] = '\0';
  }
  size_t used = strlen(c->text);
  if (used + len < sizeof(c->text)) {
    memcpy(c->text + used, text, len);
    c->text[used + len] = '\0';
  }
  ++c->pieces;
  return c->stop_after && c->pieces >= c->stop_after;
}

static void set_env(const char* name, const char* value) {
#if defined(_WIN32)
  _putenv_s(name, value ? value : "");
#else
  if (value) {
    setenv(name, value, 1);
  } else {
    unsetenv(name);
  }
#endif
}

/* A copy of the variable's value for restoring it later; NULL when it was unset. */
static char* env_copy(const char* name) {
  const char* value = getenv(name);
  if (!value) {
    return NULL;
  }
  size_t n = strlen(value);
  char* copy = malloc(n + 1);
  if (copy) {
    memcpy(copy, value, n + 1);
  }
  return copy;
}

static uairt_engine* make_engine(const char* url, const uairt_option* extra, size_t n_extra) {
  uairt_option options[4] = {{"base_url", url}};
  for (size_t i = 0; i < n_extra && i < 3; ++i) {
    options[i + 1] = extra[i];
  }
  uairt_engine* engine = NULL;
  CHECK(uairt_engine_create("llmserver", options, n_extra + 1, &engine) == UAIRT_OK);
  return engine;
}

static uairt_status load(uairt_engine* engine, const char* name, uairt_model** model) {
  uairt_model_source source = {.struct_size = sizeof(source), .path = name};
  *model = NULL;
  return uairt_model_load(engine, &source, model);
}

/* Reads `path` fully into a NUL-terminated buffer, or returns NULL. */
static char* read_text(const char* path) {
  FILE* file = fopen(path, "rb");
  if (!file) {
    return NULL;
  }
  char* data = NULL;
  size_t len = 0;
  size_t cap = 0;
  char chunk[1024];
  size_t n;
  while ((n = fread(chunk, 1, sizeof(chunk), file)) > 0) {
    if (len + n + 1 > cap) {
      size_t grown = cap ? cap * 2 : 2048;
      while (grown < len + n + 1) {
        grown *= 2;
      }
      char* bigger = realloc(data, grown);
      if (!bigger) {
        free(data);
        fclose(file);
        return NULL;
      }
      data = bigger;
      cap = grown;
    }
    memcpy(data + len, chunk, n);
    len += n;
  }
  fclose(file);
  if (!data) {
    return NULL;
  }
  data[len] = '\0';
  return data;
}

static uairt_status engine_status(const uairt_option* options, size_t n) {
  uairt_engine* engine = NULL;
  uairt_status status = uairt_engine_create("llmserver", options, n, &engine);
  if (engine) {
    uairt_engine_destroy(engine);
  }
  return status;
}

static void test_engine_options(void) {
  CHECK(engine_status(NULL, 0) == UAIRT_ERR_INVALID_ARGUMENT);
  uairt_option bad_preset[] = {{"preset", "vllm"}};
  CHECK(engine_status(bad_preset, 1) == UAIRT_ERR_INVALID_ARGUMENT);
  uairt_option bad_url[] = {{"base_url", "ftp://host"}};
  CHECK(engine_status(bad_url, 1) == UAIRT_ERR_INVALID_ARGUMENT);
  uairt_option empty_url[] = {{"base_url", "http://"}};
  CHECK(engine_status(empty_url, 1) == UAIRT_ERR_INVALID_ARGUMENT);
  uairt_option bad_timeout[] = {{"preset", "ollama"}, {"timeout_s", "0"}};
  CHECK(engine_status(bad_timeout, 2) == UAIRT_ERR_INVALID_ARGUMENT);
  uairt_option bad_key[] = {{"preset", "ollama"}, {"api_key", "a\nb"}};
  CHECK(engine_status(bad_key, 2) == UAIRT_ERR_INVALID_ARGUMENT);
  uairt_option unknown[] = {{"preset", "ollama"}, {"flavour", "x"}};
  CHECK(engine_status(unknown, 2) == UAIRT_ERR_INVALID_ARGUMENT);
  uairt_option good[] = {{"preset", "lmstudio"}};
  CHECK(engine_status(good, 1) == UAIRT_OK);

  /* api_key_env takes a variable name, not the key itself. */
  char* saved_key = env_copy("UAIRT_TEST_LLM_KEY");
  uairt_option bad_env_digit[] = {{"preset", "ollama"}, {"api_key_env", "1BAD"}};
  CHECK(engine_status(bad_env_digit, 2) == UAIRT_ERR_INVALID_ARGUMENT);
  uairt_option bad_env_empty[] = {{"preset", "ollama"}, {"api_key_env", ""}};
  CHECK(engine_status(bad_env_empty, 2) == UAIRT_ERR_INVALID_ARGUMENT);
  uairt_option bad_env_dash[] = {{"preset", "ollama"}, {"api_key_env", "A-B"}};
  CHECK(engine_status(bad_env_dash, 2) == UAIRT_ERR_INVALID_ARGUMENT);
  set_env("UAIRT_TEST_LLM_KEY", NULL);
  uairt_option unset_env[] = {{"preset", "ollama"}, {"api_key_env", "UAIRT_TEST_LLM_KEY"}};
  CHECK(engine_status(unset_env, 2) == UAIRT_ERR_INVALID_ARGUMENT);
  set_env("UAIRT_TEST_LLM_KEY", "value");
  uairt_option both_keys[] = {{"preset", "ollama"}, {"api_key", "x"}, {"api_key_env", "UAIRT_TEST_LLM_KEY"}};
  CHECK(engine_status(both_keys, 3) == UAIRT_ERR_INVALID_ARGUMENT);
  set_env("UAIRT_TEST_LLM_KEY", saved_key);
  free(saved_key);

  /* check_model is only 0 or 1. */
  uairt_option bad_check[] = {{"preset", "ollama"}, {"check_model", "yes"}};
  CHECK(engine_status(bad_check, 2) == UAIRT_ERR_INVALID_ARGUMENT);

  /* A key over http:// may only go to a loopback host. */
  const char* non_loopback[] = {"http://example.com", "http://127.0.0.1.example.com", "http://127.1",
                                "http://localhost.example.com", "http://0x7f.0.0.1"};
  for (size_t i = 0; i < sizeof(non_loopback) / sizeof(non_loopback[0]); ++i) {
    uairt_option opts[] = {{"base_url", non_loopback[i]}, {"api_key", "k"}};
    CHECK(engine_status(opts, 2) == UAIRT_ERR_INVALID_ARGUMENT);
  }
  const char* loopback[] = {"http://localhost:1", "http://LOCALHOST:1", "http://127.0.0.2:1", "http://[::1]:1",
                            "https://example.com"};
  for (size_t i = 0; i < sizeof(loopback) / sizeof(loopback[0]); ++i) {
    uairt_option opts[] = {{"base_url", loopback[i]}, {"api_key", "k"}};
    CHECK(engine_status(opts, 2) == UAIRT_OK);
  }
  uairt_option preset_key[] = {{"preset", "ollama"}, {"api_key", "k"}};
  CHECK(engine_status(preset_key, 2) == UAIRT_OK);

  /* Credentials in the URL are rejected and never echoed. */
  uairt_option cred_url[] = {{"base_url", "http://user:hunter2@127.0.0.1:1"}};
  CHECK(engine_status(cred_url, 1) == UAIRT_ERR_INVALID_ARGUMENT);
  CHECK(strstr(uairt_last_error(), "hunter2") == NULL);
  uairt_option cred_ftp[] = {{"base_url", "ftp://user:hunter2@host"}};
  CHECK(engine_status(cred_ftp, 1) == UAIRT_ERR_INVALID_ARGUMENT);
  CHECK(strstr(uairt_last_error(), "hunter2") == NULL);

  /* Cloud providers. */
  char* saved_openai = env_copy("OPENAI_API_KEY");
  set_env("OPENAI_API_KEY", "sk-test-SECRET");
  uairt_option prov_openai[] = {{"provider", "openai"}};
  CHECK(engine_status(prov_openai, 1) == UAIRT_OK);
  set_env("OPENAI_API_KEY", NULL);
  CHECK(engine_status(prov_openai, 1) == UAIRT_ERR_INVALID_ARGUMENT);
  CHECK(strstr(uairt_last_error(), "OPENAI_API_KEY") != NULL);
  CHECK(strstr(uairt_last_error(), "sk-test-SECRET") == NULL);
  uairt_option prov_bad[] = {{"provider", "nope"}};
  CHECK(engine_status(prov_bad, 1) == UAIRT_ERR_INVALID_ARGUMENT);
  uairt_option prov_preset[] = {{"provider", "openai"}, {"preset", "ollama"}};
  CHECK(engine_status(prov_preset, 2) == UAIRT_ERR_INVALID_ARGUMENT);
  uairt_option prov_anthropic[] = {{"provider", "anthropic"}, {"api_key", "sk-test-SECRET"}};
  CHECK(engine_status(prov_anthropic, 2) == UAIRT_OK);
  uairt_option prov_gemini[] = {{"provider", "gemini"}, {"api_key", "sk-test-SECRET"}};
  CHECK(engine_status(prov_gemini, 2) == UAIRT_OK);
  set_env("OPENAI_API_KEY", saved_openai);
  free(saved_openai);
}

static void test_load(const char* url, const char* keyed_url) {
  uairt_model* model = NULL;

  uairt_engine* engine = make_engine(url, NULL, 0);
  CHECK(load(engine, "nope", &model) == UAIRT_ERR_NOT_FOUND);
  CHECK(strstr(uairt_last_error(), "nope") != NULL);
  uairt_model_source memory = {.struct_size = sizeof(memory), .data = "x", .size = 1};
  CHECK(uairt_model_load(engine, &memory, &model) == UAIRT_ERR_UNSUPPORTED);
  CHECK(load(engine, "", &model) == UAIRT_ERR_INVALID_ARGUMENT);
  CHECK(load(engine, "tagged", &model) == UAIRT_OK); /* the server lists "tagged:latest" */
  uairt_model_destroy(model);
  CHECK(load(engine, "tagged:lat", &model) == UAIRT_ERR_NOT_FOUND);
  CHECK(load(engine, "fake-model", &model) == UAIRT_OK);
  if (model) {
    CHECK(uairt_model_num_inputs(model) == 0);
    CHECK(uairt_model_run(model, NULL, 0, NULL, 0) == UAIRT_ERR_UNSUPPORTED);
    size_t count = 0;
    CHECK(uairt_model_tokenize(model, "a", 1, 0, NULL, 0, &count) == UAIRT_ERR_UNSUPPORTED);
    uairt_model_destroy(model);
  }

  /* Gateway-style model ids contain a slash; gateways can also use a name like "auto". */
  CHECK(load(engine, "openai/gpt-4.1-mini", &model) == UAIRT_OK);
  if (model) {
    uairt_model_destroy(model);
  }
  CHECK(load(engine, "auto", &model) == UAIRT_OK);
  if (model) {
    uairt_model_destroy(model);
  }

  /* Google lists "models/<name>" and accepts "<name>"; both must match. */
  CHECK(load(engine, "gemini-test", &model) == UAIRT_OK);
  if (model) {
    uairt_model_destroy(model);
  }
  CHECK(load(engine, "models/gemini-test", &model) == UAIRT_OK);
  if (model) {
    uairt_model_destroy(model);
  }
  uairt_engine_destroy(engine);

  /* check_model=0 trusts the given name without asking /v1/models. */
  uairt_option no_check[] = {{"check_model", "0"}};
  uairt_engine* skip = make_engine(url, no_check, 1);
  CHECK(load(skip, "not-listed", &model) == UAIRT_OK);
  if (model) {
    collector_t skip_out = {0};
    CHECK(uairt_model_complete(model, "hi", NULL, 0, collect, &skip_out) == UAIRT_OK);
    CHECK(strncmp(skip_out.text, "model=not-listed;", 17) == 0);
    uairt_model_destroy(model);
  }
  uairt_engine_destroy(skip);

  /* SGLang serves one model, which it also answers to as "default". */
  uairt_option options[] = {{"base_url", url}, {"preset", "sglang"}};
  uairt_engine* sg = NULL;
  CHECK(uairt_engine_create("llmserver", options, 2, &sg) == UAIRT_OK);
  CHECK(load(sg, "default", &model) == UAIRT_OK);
  if (model) {
    uairt_model_destroy(model);
  }
  uairt_engine_destroy(sg);

  uairt_engine* nobody = make_engine("http://127.0.0.1:1", NULL, 0);
  CHECK(load(nobody, "fake-model", &model) == UAIRT_ERR_IO);
  CHECK(strstr(uairt_last_error(), "cannot reach") != NULL);
  uairt_engine_destroy(nobody);

  uairt_engine* keyless = make_engine(keyed_url, NULL, 0);
  CHECK(load(keyless, "fake-model", &model) == UAIRT_ERR_INVALID_ARGUMENT);
  CHECK(strstr(uairt_last_error(), "bad key") != NULL);
  uairt_engine_destroy(keyless);
}

static void test_multimodal(uairt_model* model, const char* dir) {
  char img[1024];
  char wav[1024];
  char txt[1024];
  char missing[1024];
  snprintf(img, sizeof(img), "%s/img.png", dir);
  snprintf(wav, sizeof(wav), "%s/clip.wav", dir);
  snprintf(txt, sizeof(txt), "%s/notes.txt", dir);
  snprintf(missing, sizeof(missing), "%s/missing.png", dir);

  collector_t out;

  /* A local image becomes a data: URI; a 12-byte file encodes to a known length. */
  uairt_option image_file[] = {{"image", img}};
  memset(&out, 0, sizeof(out));
  CHECK(uairt_model_complete(model, "look", image_file, 1, collect, &out) == UAIRT_OK);
  CHECK(strstr(out.text, "text:look|image:data:image/png;base64,len=12") != NULL);

  /* An http(s) image URL is sent as is. */
  uairt_option image_url[] = {{"image", "https://example.com/cat.jpg"}};
  memset(&out, 0, sizeof(out));
  CHECK(uairt_model_complete(model, "look", image_url, 1, collect, &out) == UAIRT_OK);
  CHECK(strstr(out.text, "text:look|image:https://example.com/cat.jpg") != NULL);

  /* A data:image/ URI passes through untouched. */
  uairt_option image_data[] = {{"image", "data:image/gif;base64,R0lGODlh"}};
  memset(&out, 0, sizeof(out));
  CHECK(uairt_model_complete(model, "look", image_data, 1, collect, &out) == UAIRT_OK);
  CHECK(strstr(out.text, "text:look|image:data:image/gif;base64,len=6") != NULL);

  /* Audio is base64 data plus a format. */
  uairt_option audio_file[] = {{"audio", wav}};
  memset(&out, 0, sizeof(out));
  CHECK(uairt_model_complete(model, "look", audio_file, 1, collect, &out) == UAIRT_OK);
  CHECK(strstr(out.text, "text:look|audio:wav,len=12") != NULL);

  /* The parts keep the option order. */
  uairt_option both[] = {{"image", img}, {"audio", wav}};
  memset(&out, 0, sizeof(out));
  CHECK(uairt_model_complete(model, "look", both, 2, collect, &out) == UAIRT_OK);
  CHECK(strstr(out.text, "text:look|image:data:image/png;base64,len=12|audio:wav,len=12") != NULL);

  /* Errors happen before any request is made. */
  uairt_option bad_image[] = {{"image", txt}};
  CHECK(uairt_model_complete(model, "look", bad_image, 1, collect, &out) == UAIRT_ERR_INVALID_ARGUMENT);
  uairt_option missing_image[] = {{"image", missing}};
  CHECK(uairt_model_complete(model, "look", missing_image, 1, collect, &out) == UAIRT_ERR_NOT_FOUND);
  uairt_option bad_audio[] = {{"audio", "https://x/a.wav"}};
  CHECK(uairt_model_complete(model, "look", bad_audio, 1, collect, &out) != UAIRT_OK);
  uairt_option empty_image[] = {{"image", ""}};
  CHECK(uairt_model_complete(model, "look", empty_image, 1, collect, &out) == UAIRT_ERR_INVALID_ARGUMENT);

  uairt_option many[17];
  for (size_t i = 0; i < sizeof(many) / sizeof(many[0]); ++i) {
    many[i].key = "image";
    many[i].value = "https://example.com/x.jpg";
  }
  CHECK(uairt_model_complete(model, "look", many, sizeof(many) / sizeof(many[0]), collect, &out) ==
        UAIRT_ERR_INVALID_ARGUMENT);
}

static void test_complete(const char* url, const char* keyed_url, const char* url_v1, const char* fixture_dir) {
  uairt_engine* engine = make_engine(url, NULL, 0);
  uairt_model* model = NULL;
  CHECK(load(engine, "fake-model", &model) == UAIRT_OK);
  if (!model) {
    uairt_engine_destroy(engine);
    return;
  }

  collector_t out = {0};
  CHECK(uairt_model_complete(model, "hi", NULL, 0, collect, &out) == UAIRT_OK);
  CHECK(strcmp(out.text, "model=fake-model;sys=;max=None;temp=None;top_p=None;seed=None;key=;prompt=hi") == 0);
  CHECK(out.pieces > 1);
  CHECK(strstr(out.text, "AFTER-DONE") == NULL);

  /* Quotes, a newline, a control character and non-ASCII text survive both directions. */
  const char* awkward = "say \"hi\"\n\tback\\slash \x01 h\xC3\xA9llo \xE2\x9C\x93 \xF0\x9F\x98\x80";
  uairt_option options[] = {{"system", "be brief"}, {"max_tokens", "16"}, {"temperature", "0.5"},
                            {"top_p", "1"}, {"seed", "7"}};
  memset(&out, 0, sizeof(out));
  CHECK(uairt_model_complete(model, awkward, options, 5, collect, &out) == UAIRT_OK);
  char expected[1024];
  snprintf(expected, sizeof(expected),
           "model=fake-model;sys=be brief;max=16;temp=0.5;top_p=1;seed=7;key=;prompt=%s", awkward);
  CHECK(strcmp(out.text, expected) == 0);

  memset(&out, 0, sizeof(out));
  out.stop_after = 2;
  CHECK(uairt_model_complete(model, "__count__", NULL, 0, collect, &out) == UAIRT_OK);
  CHECK(out.pieces == 2);

  memset(&out, 0, sizeof(out));
  CHECK(uairt_model_complete(model, "__error500__", NULL, 0, collect, &out) == UAIRT_ERR_RUNTIME);
  CHECK(strstr(uairt_last_error(), "boom") != NULL);
  CHECK(out.pieces == 0);

  memset(&out, 0, sizeof(out));
  CHECK(uairt_model_complete(model, "__midstream__", NULL, 0, collect, &out) == UAIRT_ERR_RUNTIME);
  CHECK(strstr(uairt_last_error(), "out of memory") != NULL);
  CHECK(strcmp(out.text, "partial") == 0);

  /* A 429 is a runtime error, not a bad request. */
  memset(&out, 0, sizeof(out));
  CHECK(uairt_model_complete(model, "__ratelimit__", NULL, 0, collect, &out) == UAIRT_ERR_RUNTIME);
  CHECK(strstr(uairt_last_error(), "429") != NULL);

  /* A 408 is a runtime error too. */
  memset(&out, 0, sizeof(out));
  CHECK(uairt_model_complete(model, "__timeout408__", NULL, 0, collect, &out) == UAIRT_ERR_RUNTIME);
  CHECK(strstr(uairt_last_error(), "408") != NULL);

  /* An array-wrapped error body is read too. */
  memset(&out, 0, sizeof(out));
  CHECK(uairt_model_complete(model, "__array_error__", NULL, 0, collect, &out) == UAIRT_ERR_INVALID_ARGUMENT);
  CHECK(strstr(uairt_last_error(), "array style error") != NULL);

  uairt_option zero_tokens[] = {{"max_tokens", "0"}};
  uairt_option hot[] = {{"temperature", "3"}};
  uairt_option bad_number[] = {{"temperature", "1e"}};
  uairt_option hex[] = {{"temperature", "0x1"}};
  uairt_option no_top_p[] = {{"top_p", "0"}};
  uairt_option negative_seed[] = {{"seed", "-1"}};
  uairt_option unknown[] = {{"mirostat", "1"}};
  const uairt_option* invalid[] = {zero_tokens, hot, bad_number, hex, no_top_p, negative_seed, unknown};
  for (size_t i = 0; i < sizeof(invalid) / sizeof(invalid[0]); ++i) {
    CHECK(uairt_model_complete(model, "hi", invalid[i], 1, collect, &out) == UAIRT_ERR_INVALID_ARGUMENT);
  }
  CHECK(uairt_model_complete(model, NULL, NULL, 0, collect, &out) == UAIRT_ERR_INVALID_ARGUMENT);
  CHECK(uairt_model_complete(model, "hi", NULL, 0, NULL, &out) == UAIRT_ERR_INVALID_ARGUMENT);

  /* Images and audio. */
  test_multimodal(model, fixture_dir);

  uairt_model_destroy(model);

  CHECK(load(engine, "gone", &model) == UAIRT_OK);
  if (model) {
    CHECK(uairt_model_complete(model, "hi", NULL, 0, collect, &out) == UAIRT_ERR_NOT_FOUND);
    uairt_model_destroy(model);
  }
  uairt_engine_destroy(engine);

  /* A base_url that already ends in /v1 must not become /v1/v1. */
  uairt_engine* v1 = make_engine(url_v1, NULL, 0);
  uairt_model* v1_model = NULL;
  CHECK(load(v1, "fake-model", &v1_model) == UAIRT_OK);
  if (v1_model) {
    memset(&out, 0, sizeof(out));
    CHECK(uairt_model_complete(v1_model, "hi", NULL, 0, collect, &out) == UAIRT_OK);
    CHECK(strcmp(out.text, "model=fake-model;sys=;max=None;temp=None;top_p=None;seed=None;key=;prompt=hi") == 0);
    uairt_model_destroy(v1_model);
  }
  uairt_engine_destroy(v1);

  /* A provider root overridden by base_url still works; its key goes over loopback http. */
  uairt_option override[] = {{"provider", "openai"}, {"base_url", url}, {"api_key", "k"}};
  uairt_engine* prov = NULL;
  CHECK(uairt_engine_create("llmserver", override, 3, &prov) == UAIRT_OK);
  if (prov) {
    CHECK(load(prov, "fake-model", &model) == UAIRT_OK);
    if (model) {
      memset(&out, 0, sizeof(out));
      CHECK(uairt_model_complete(model, "hi", NULL, 0, collect, &out) == UAIRT_OK);
      uairt_model_destroy(model);
    }
    uairt_engine_destroy(prov);
  }

  /* The key can also come from an environment variable. */
  char* saved_key = env_copy("UAIRT_TEST_LLM_KEY");
  set_env("UAIRT_TEST_LLM_KEY", "secret");
  uairt_option env_key[] = {{"api_key_env", "UAIRT_TEST_LLM_KEY"}};
  uairt_engine* keyed_env = make_engine(keyed_url, env_key, 1);
  CHECK(load(keyed_env, "fake-model", &model) == UAIRT_OK);
  if (model) {
    memset(&out, 0, sizeof(out));
    CHECK(uairt_model_complete(model, "hi", NULL, 0, collect, &out) == UAIRT_OK);
    CHECK(strstr(out.text, ";key=secret;") != NULL);
    uairt_model_destroy(model);
  }
  uairt_engine_destroy(keyed_env);
  set_env("UAIRT_TEST_LLM_KEY", saved_key);
  free(saved_key);

  uairt_option key[] = {{"api_key", "secret"}};
  uairt_engine* keyed = make_engine(keyed_url, key, 1);
  CHECK(load(keyed, "fake-model", &model) == UAIRT_OK);
  if (model) {
    memset(&out, 0, sizeof(out));
    CHECK(uairt_model_complete(model, "hi", NULL, 0, collect, &out) == UAIRT_OK);
    CHECK(strstr(out.text, ";key=secret;") != NULL);
    uairt_model_destroy(model);
  }
  uairt_engine_destroy(keyed);
}

static void test_embed(const char* url, const char* keyed_url, const char* dir) {
  uairt_engine* engine = make_engine(url, NULL, 0);
  uairt_model* model = NULL;
  CHECK(load(engine, "fake-model", &model) == UAIRT_OK);
  if (!model) {
    uairt_engine_destroy(engine);
    return;
  }

  /* A size query costs one request and reports the dimension. */
  size_t n = 0;
  CHECK(uairt_model_embed(model, "hi", NULL, 0, NULL, 0, &n) == UAIRT_ERR_INVALID_ARGUMENT);
  CHECK(n == 2);
  float one = 0.0f;
  CHECK(uairt_model_embed(model, "hi", NULL, 0, &one, 1, &n) == UAIRT_ERR_INVALID_ARGUMENT);
  CHECK(n == 2);

  /* [3, 4] normalized on our side. */
  float v[2] = {0.0f, 0.0f};
  CHECK(uairt_model_embed(model, "hi", NULL, 0, v, 2, &n) == UAIRT_OK);
  CHECK(n == 2 && fabsf(v[0] - 0.6f) < 1e-6f && fabsf(v[1] - 0.8f) < 1e-6f);

  uairt_option raw[] = {{"normalize", "false"}};
  memset(v, 0, sizeof(v));
  CHECK(uairt_model_embed(model, "hi", raw, 1, v, 2, &n) == UAIRT_OK);
  CHECK(n == 2 && fabsf(v[0] - 3.0f) < 1e-6f && fabsf(v[1] - 4.0f) < 1e-6f);

  /* dimensions is sent as a parsed integer, so '+2' becomes a valid JSON "dimensions": 2. */
  uairt_option dims[] = {{"dimensions", "+2"}, {"normalize", "false"}};
  memset(v, 0, sizeof(v));
  CHECK(uairt_model_embed(model, "probe", dims, 2, v, 2, &n) == UAIRT_OK);
  CHECK(n == 2 && fabsf(v[0] - 1.0f) < 1e-6f && fabsf(v[1] - 2.0f) < 1e-6f);
  char path[1024];
  snprintf(path, sizeof(path), "%s/last_embeddings.json", dir);
  char* recorded = read_text(path);
  CHECK(recorded != NULL);
  if (recorded) {
    CHECK(strstr(recorded, "\"dimensions\": 2") != NULL);
    CHECK(strstr(recorded, "\"encoding_format\": \"float\"") != NULL);
    free(recorded);
  }

  uairt_option pooling[] = {{"pooling", "mean"}};
  uairt_option bad_dim[] = {{"dimensions", "abc"}};
  uairt_option unknown[] = {{"foo", "1"}};
  CHECK(uairt_model_embed(model, "hi", pooling, 1, v, 2, &n) == UAIRT_ERR_INVALID_ARGUMENT);
  CHECK(strstr(uairt_last_error(), "pooling is chosen by the server") != NULL);
  CHECK(uairt_model_embed(model, "hi", bad_dim, 1, v, 2, &n) == UAIRT_ERR_INVALID_ARGUMENT);
  CHECK(uairt_model_embed(model, "hi", unknown, 1, v, 2, &n) == UAIRT_ERR_INVALID_ARGUMENT);
  CHECK(strstr(uairt_last_error(), "unknown option 'foo'") != NULL);

  CHECK(uairt_model_embed(model, "bad-shape", NULL, 0, v, 2, &n) == UAIRT_ERR_RUNTIME);
  CHECK(uairt_model_embed(model, "big", NULL, 0, v, 2, &n) == UAIRT_ERR_RUNTIME);
  CHECK(uairt_model_embed(model, "huge", NULL, 0, v, 2, &n) == UAIRT_ERR_RUNTIME);

  uairt_model_destroy(model);
  uairt_engine_destroy(engine);

  /* A 401 from the server maps to INVALID_ARGUMENT, as it already does for other calls. */
  uairt_option no_check[] = {{"check_model", "0"}};
  uairt_engine* keyed = make_engine(keyed_url, no_check, 1);
  CHECK(load(keyed, "fake-model", &model) == UAIRT_OK);
  if (model) {
    CHECK(uairt_model_embed(model, "hi", NULL, 0, v, 2, &n) == UAIRT_ERR_INVALID_ARGUMENT);
    CHECK(strstr(uairt_last_error(), "bad key") != NULL);
    uairt_model_destroy(model);
  }
  uairt_engine_destroy(keyed);
}

static void test_unsupported_backend(const char* reference) {
  if (strcmp(reference, "-") == 0) {
    return;
  }
  CHECK(uairt_load_backend_library(reference) == UAIRT_OK);
  uairt_engine* engine = NULL;
  uairt_model* model = NULL;
  CHECK(uairt_engine_create("reference", NULL, 0, &engine) == UAIRT_OK);
  if (engine && load(engine, "unused", &model) == UAIRT_OK) {
    collector_t out = {0};
    CHECK(uairt_model_complete(model, "hi", NULL, 0, collect, &out) == UAIRT_ERR_UNSUPPORTED);
    CHECK(out.pieces == 0);
    uairt_model_destroy(model);
  }
  uairt_engine_destroy(engine);
}

int main(int argc, char** argv) {
  if (argc != 7) {
    fprintf(stderr, "usage: %s <plugin> <reference plugin or -> <url> <keyed url> <url ending in /v1> <fixture dir>\n",
            argv[0]);
    return 2;
  }
  if (uairt_load_backend_library(argv[1]) != UAIRT_OK) {
    fprintf(stderr, "cannot load %s: %s\n", argv[1], uairt_last_error());
    return 2;
  }
  test_engine_options();
  test_load(argv[3], argv[4]);
  test_complete(argv[3], argv[4], argv[5], argv[6]);
  test_embed(argv[3], argv[4], argv[6]);
  test_unsupported_backend(argv[2]);
  if (g_failures) {
    fprintf(stderr, "%d check(s) failed\n", g_failures);
    return 1;
  }
  puts("llmserver: all checks passed");
  return 0;
}
