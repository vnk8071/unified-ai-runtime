/* SPDX-License-Identifier: Apache-2.0 */
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <stdlib.h>

#include <uairt/uairt.h>

static int g_failures;

#define CHECK(cond)                                                                   \
  do {                                                                                \
    if (!(cond)) {                                                                    \
      fprintf(stderr, "%s:%d: CHECK failed: %s (%s)\n", __FILE__, __LINE__, #cond,    \
              uairt_last_error());                                                    \
      ++g_failures;                                                                   \
    }                                                                                 \
  } while (0)

static void write_file(const char* path, const void* data, size_t size) {
  FILE* file = fopen(path, "wb");
  if (file) {
    fwrite(data, 1, size, file);
    fclose(file);
  }
}

/* Loads `path` on a fresh engine and returns the status; the model, if any, is destroyed. */
static uairt_status try_load(const char* path) {
  uairt_engine* engine = NULL;
  uairt_option cpu = {"n_gpu_layers", "0"};
  if (uairt_engine_create("llamacpp", &cpu, 1, &engine) != UAIRT_OK) {
    return UAIRT_ERR_RUNTIME;
  }
  uairt_model_source source = {.struct_size = sizeof(source), .path = path};
  uairt_model* model = NULL;
  uairt_status status = uairt_model_load(engine, &source, &model);
  if (model) {
    uairt_model_destroy(model);
  }
  uairt_engine_destroy(engine);
  return status;
}

static size_t argmax(const float* values, size_t count) {
  size_t best = 0;
  for (size_t i = 1; i < count; ++i) {
    if (values[i] > values[best]) {
      best = i;
    }
  }
  return best;
}

/* Tokenizes `text` into a malloc'd array, sizing the buffer with a capacity-0 call. */
static int32_t* tokenize_all(const uairt_model* model, const char* text, int add_special, size_t* count) {
  size_t needed = 0;
  size_t length = strlen(text);
  uairt_status status = uairt_model_tokenize(model, text, length, add_special, NULL, 0, &needed);
  CHECK(status == UAIRT_OK || status == UAIRT_ERR_INVALID_ARGUMENT);
  int32_t* tokens = malloc((needed ? needed : 1) * sizeof(int32_t));
  CHECK(uairt_model_tokenize(model, text, length, add_special, tokens, needed, count) == UAIRT_OK);
  CHECK(*count == needed);
  return tokens;
}

static char* detokenize_all(const uairt_model* model, const int32_t* tokens, size_t count) {
  size_t nbytes = 0;
  uairt_status status = uairt_model_detokenize(model, tokens, count, NULL, 0, &nbytes);
  CHECK(status == UAIRT_OK || status == UAIRT_ERR_INVALID_ARGUMENT);
  char* text = malloc(nbytes + 1);
  CHECK(uairt_model_detokenize(model, tokens, count, text, nbytes, &nbytes) == UAIRT_OK);
  text[nbytes] = 0;
  return text;
}

typedef struct {
  char text[8192];
  size_t pieces;
  size_t stop_after; /* 0: never */
} collector_t;

static int collect(const char* text, size_t len, void* user_data) {
  collector_t* c = user_data;
  size_t used = strlen(c->text);
  if (used + len < sizeof(c->text)) {
    memcpy(c->text + used, text, len);
    c->text[used + len] = '\0';
  }
  ++c->pieces;
  return c->stop_after && c->pieces >= c->stop_after;
}

static uairt_status complete_with(uairt_model* model, const char* prompt, const uairt_option* options, size_t n,
                                  collector_t* out, size_t stop_after) {
  memset(out, 0, sizeof(*out));
  out->stop_after = stop_after;
  return uairt_model_complete(model, prompt, options, n, collect, out);
}

static void test_complete(uairt_model* model) {
  collector_t a, b;
  uairt_option greedy[] = {{"max_tokens", "24"}, {"temperature", "0"}};
  CHECK(complete_with(model, "Name three colors.", greedy, 2, &a, 0) == UAIRT_OK);
  CHECK(a.text[0] != '\0' && a.pieces >= 1 && a.pieces <= 24);
  CHECK(complete_with(model, "Name three colors.", greedy, 2, &b, 0) == UAIRT_OK);
  CHECK(strcmp(a.text, b.text) == 0);

  /* No options is greedy, the same as temperature 0. */
  uairt_option cap[] = {{"max_tokens", "24"}};
  CHECK(complete_with(model, "Name three colors.", cap, 1, &b, 0) == UAIRT_OK);
  CHECK(strcmp(a.text, b.text) == 0);

  uairt_option seeded[] = {{"max_tokens", "16"}, {"temperature", "0.8"}, {"top_p", "0.9"}, {"seed", "3"}};
  CHECK(complete_with(model, "Tell me a story.", seeded, 4, &a, 0) == UAIRT_OK);
  CHECK(complete_with(model, "Tell me a story.", seeded, 4, &b, 0) == UAIRT_OK);
  CHECK(a.text[0] != '\0' && strcmp(a.text, b.text) == 0);

  uairt_option system[] = {{"max_tokens", "16"}, {"system", "Answer in French."}};
  CHECK(complete_with(model, "Hello!", system, 2, &a, 0) == UAIRT_OK && a.text[0] != '\0');

  uairt_option longer[] = {{"max_tokens", "40"}};
  CHECK(complete_with(model, "Write a long story about a dragon.", longer, 1, &a, 2) == UAIRT_OK);
  CHECK(a.pieces == 2);

  /* A multi-byte character is never split between two pieces. */
  uairt_option unicode[] = {{"max_tokens", "40"}};
  CHECK(complete_with(model, "Say hello in Japanese and Chinese.", unicode, 1, &a, 0) == UAIRT_OK);
  size_t i = 0, len = strlen(a.text);
  while (i < len) {
    unsigned char c = (unsigned char)a.text[i];
    size_t n = c < 0x80 ? 1 : c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC0 ? 2 : 0;
    CHECK(n != 0 && i + n <= len);
    i += n ? n : 1;
  }

  uairt_option zero[] = {{"max_tokens", "0"}};
  uairt_option hot[] = {{"temperature", "3"}};
  uairt_option word[] = {{"temperature", "warm"}};
  uairt_option no_top_p[] = {{"top_p", "0"}};
  uairt_option negative[] = {{"seed", "-1"}};
  uairt_option unknown[] = {{"mirostat", "1"}};
  const uairt_option* invalid[] = {zero, hot, word, no_top_p, negative, unknown};
  for (size_t k = 0; k < sizeof(invalid) / sizeof(invalid[0]); ++k) {
    CHECK(complete_with(model, "hi", invalid[k], 1, &a, 0) == UAIRT_ERR_INVALID_ARGUMENT);
    CHECK(a.pieces == 0);
  }
  CHECK(uairt_model_complete(model, NULL, NULL, 0, collect, &a) == UAIRT_ERR_INVALID_ARGUMENT);
  CHECK(uairt_model_complete(model, "hi", NULL, 0, NULL, &a) == UAIRT_ERR_INVALID_ARGUMENT);

  /* A prompt that does not fit the requested context is refused before any work. */
  uairt_option tiny_ctx = {"n_ctx", "16"};
  size_t big_len = 20000;
  char* big = malloc(big_len + 1);
  for (size_t k = 0; k < big_len; ++k) {
    big[k] = k % 2 ? ' ' : 'a';
  }
  big[big_len] = '\0';
  CHECK(complete_with(model, big, &tiny_ctx, 1, &a, 0) == UAIRT_ERR_INVALID_ARGUMENT);
  CHECK(strstr(uairt_last_error(), "context") != NULL);
  free(big);
}

static void test_model(const char* model_path) {
  uairt_engine* engine = NULL;
  uairt_option cpu = {"n_gpu_layers", "0"};
  CHECK(uairt_engine_create("llamacpp", &cpu, 1, &engine) == UAIRT_OK);
  uairt_model_source source = {.struct_size = sizeof(source), .path = model_path};
  uairt_model* model = NULL;
  CHECK(uairt_model_load(engine, &source, &model) == UAIRT_OK);
  if (!model) {
    uairt_engine_destroy(engine);
    return;
  }
  CHECK(uairt_model_num_inputs(model) == 0 && uairt_model_num_outputs(model) == 0);
  CHECK(uairt_model_run(model, NULL, 0, NULL, 0) == UAIRT_ERR_UNSUPPORTED);
  test_complete(model);

  /* Embeddings: a generative model has no pooling, so the default is refused; pooling=mean works. */
  {
    size_t n = 0;
    uairt_status s = uairt_model_embed(model, "hello", NULL, 0, NULL, 0, &n);
    CHECK(s == UAIRT_ERR_UNSUPPORTED || (s == UAIRT_ERR_INVALID_ARGUMENT && n > 0));
    if (s == UAIRT_ERR_UNSUPPORTED) {
      CHECK(strstr(uairt_last_error(), "pooling") != NULL);
    }

    uairt_option mean = {"pooling", "mean"};
    n = 0;
    CHECK(uairt_model_embed(model, "hello", &mean, 1, NULL, 0, &n) == UAIRT_ERR_INVALID_ARGUMENT);
    CHECK(n > 0);
    size_t dim = n;
    float* vec = malloc(dim * sizeof(float));
    CHECK(uairt_model_embed(model, "hello", &mean, 1, vec, dim - 1, &n) == UAIRT_ERR_INVALID_ARGUMENT);
    CHECK(n == dim);
    CHECK(uairt_model_embed(model, "hello", &mean, 1, vec, dim, &n) == UAIRT_OK);
    double sq = 0.0;
    for (size_t i = 0; i < dim; ++i) {
      sq += (double)vec[i] * (double)vec[i];
    }
    CHECK(fabs(sq - 1.0) < 1e-3);

    uairt_option raw[] = {{"pooling", "mean"}, {"normalize", "false"}};
    CHECK(uairt_model_embed(model, "hello", raw, 2, vec, dim, &n) == UAIRT_OK);
    int nonzero = 0;
    for (size_t i = 0; i < dim; ++i) {
      if (vec[i] != 0.0f) {
        nonzero = 1;
        break;
      }
    }
    CHECK(nonzero);
    free(vec);

    uairt_option none = {"pooling", "none"};
    uairt_option maybe = {"normalize", "maybe"};
    uairt_option foo = {"foo", "1"};
    CHECK(uairt_model_embed(model, "hello", &none, 1, NULL, 0, &n) == UAIRT_ERR_INVALID_ARGUMENT);
    CHECK(uairt_model_embed(model, "hello", &maybe, 1, NULL, 0, &n) == UAIRT_ERR_INVALID_ARGUMENT);
    CHECK(uairt_model_embed(model, "hello", &foo, 1, NULL, 0, &n) == UAIRT_ERR_INVALID_ARGUMENT);
  }

  /* Media options without a projector: syntax errors first, then the mmproj error. */
  {
    collector_t a;
    uairt_option url = {"image", "https://example.com/a.png"};
    CHECK(complete_with(model, "describe", &url, 1, &a, 0) == UAIRT_ERR_INVALID_ARGUMENT);

    uairt_option ogg = {"audio", "x.ogg"};
    CHECK(complete_with(model, "describe", &ogg, 1, &a, 0) == UAIRT_ERR_INVALID_ARGUMENT);

    uairt_option file = {"image", model_path};
    CHECK(complete_with(model, "describe", &file, 1, &a, 0) == UAIRT_ERR_UNSUPPORTED);
    CHECK(strstr(uairt_last_error(), "mmproj") != NULL);

    uairt_option marker_img = {"image", model_path};
    CHECK(complete_with(model, "look at <__media__>", &marker_img, 1, &a, 0) == UAIRT_ERR_INVALID_ARGUMENT);

    uairt_option many[17];
    for (int k = 0; k < 17; ++k) {
      many[k].key = "image";
      many[k].value = model_path;
    }
    CHECK(complete_with(model, "describe", many, 17, &a, 0) == UAIRT_ERR_INVALID_ARGUMENT);
  }

  /* A projector path that cannot be opened fails at model load. */
  {
    uairt_engine* proj_engine = NULL;
    uairt_option proj[] = {{"n_gpu_layers", "0"}, {"mmproj", "/nonexistent/mmproj.gguf"}};
    CHECK(uairt_engine_create("llamacpp", proj, 2, &proj_engine) == UAIRT_OK);
    if (proj_engine) {
      uairt_model* proj_model = NULL;
      uairt_model_source proj_source = {.struct_size = sizeof(proj_source), .path = model_path};
      CHECK(uairt_model_load(proj_engine, &proj_source, &proj_model) == UAIRT_ERR_IO);
      CHECK(strstr(uairt_last_error(), "mmproj") != NULL);
      CHECK(proj_model == NULL);
      uairt_engine_destroy(proj_engine);
    }
  }

  size_t vocab = 0;
  CHECK(uairt_model_vocab_size(model, &vocab) == UAIRT_OK && vocab > 1000);

  /* Round trips, including multi-byte text. */
  const char* texts[] = {"Hello, world", "h\xc3\xa9llo \xe6\x97\xa5\xe6\x9c\xac"};
  for (size_t i = 0; i < 2; ++i) {
    size_t count = 0;
    int32_t* tokens = tokenize_all(model, texts[i], 0, &count);
    CHECK(count > 0);
    char* back = detokenize_all(model, tokens, count);
    CHECK(strcmp(back, texts[i]) == 0);
    free(back);
    free(tokens);
  }

  /* Empty input. */
  size_t count = 99;
  int32_t one[1];
  CHECK(uairt_model_tokenize(model, "", 0, 0, one, 1, &count) == UAIRT_OK && count == 0);
  size_t nbytes = 99;
  CHECK(uairt_model_detokenize(model, NULL, 0, NULL, 0, &nbytes) == UAIRT_OK && nbytes == 0);

  /* A buffer that is too small reports the size needed. */
  size_t needed = 0;
  int32_t tiny[1];
  CHECK(uairt_model_tokenize(model, "Hello, world", 12, 0, tiny, 1, &needed) == UAIRT_ERR_INVALID_ARGUMENT);
  CHECK(needed > 1);

  /* Token ids outside the vocabulary are an error, not an abort. */
  char buffer[64];
  int32_t out_of_range[1] = {(int32_t)vocab};
  CHECK(uairt_model_detokenize(model, out_of_range, 1, buffer, sizeof(buffer), &nbytes) == UAIRT_ERR_INVALID_ARGUMENT);
  int32_t negative[1] = {-5};
  CHECK(uairt_model_detokenize(model, negative, 1, buffer, sizeof(buffer), &nbytes) == UAIRT_ERR_INVALID_ARGUMENT);

  /* Session options. */
  uairt_session* session = NULL;
  uairt_option zero = {"n_ctx", "0"};
  uairt_option word = {"n_ctx", "lots"};
  uairt_option unknown = {"nope", "1"};
  CHECK(uairt_session_create(model, &zero, 1, &session) == UAIRT_ERR_INVALID_ARGUMENT);
  CHECK(uairt_session_create(model, &word, 1, &session) == UAIRT_ERR_INVALID_ARGUMENT);
  CHECK(uairt_session_create(model, &unknown, 1, &session) == UAIRT_ERR_INVALID_ARGUMENT);
  CHECK(session == NULL);

  uairt_option ctx = {"n_ctx", "1024"};
  CHECK(uairt_session_create(model, &ctx, 1, &session) == UAIRT_OK);
  if (!session) {
    uairt_model_destroy(model);
    uairt_engine_destroy(engine);
    return;
  }
  float* logits = malloc(vocab * sizeof(float));
  size_t n = 0, position = 99;
  CHECK(uairt_session_logits(session, logits, vocab, &n) == UAIRT_ERR_INVALID_ARGUMENT);

  size_t prompt_count = 0;
  int32_t* prompt = tokenize_all(model, "The capital of France is", 1, &prompt_count);
  CHECK(uairt_session_append(session, prompt, prompt_count) == UAIRT_OK);
  CHECK(uairt_session_position(session, &position) == UAIRT_OK && position == prompt_count);
  CHECK(uairt_session_logits(session, logits, vocab, &n) == UAIRT_OK && n == vocab);
  for (size_t i = 0; i < n; ++i) {
    if (!isfinite(logits[i])) {
      CHECK(!"logits must be finite");
      break;
    }
  }
  n = 0;
  CHECK(uairt_session_logits(session, logits, 10, &n) == UAIRT_ERR_INVALID_ARGUMENT && n == vocab);

  /* Deterministic: the same prompt after a reset gives identical logits (the cache is really cleared). */
  float* first = malloc(vocab * sizeof(float));
  memcpy(first, logits, vocab * sizeof(float));
  CHECK(uairt_session_reset(session) == UAIRT_OK);
  CHECK(uairt_session_position(session, &position) == UAIRT_OK && position == 0);
  CHECK(uairt_session_logits(session, logits, vocab, &n) == UAIRT_ERR_INVALID_ARGUMENT);
  CHECK(uairt_session_append(session, prompt, prompt_count) == UAIRT_OK);
  CHECK(uairt_session_logits(session, logits, vocab, &n) == UAIRT_OK);
  CHECK(memcmp(first, logits, vocab * sizeof(float)) == 0);

  /* Token ids out of range do not reach llama.cpp. */
  int32_t bad[1] = {(int32_t)vocab};
  CHECK(uairt_session_append(session, bad, 1) == UAIRT_ERR_INVALID_ARGUMENT);
  bad[0] = -1;
  CHECK(uairt_session_append(session, bad, 1) == UAIRT_ERR_INVALID_ARGUMENT);
  CHECK(uairt_session_append(session, NULL, 0) == UAIRT_OK);

  /* Two sessions on one model do not share a cache. */
  uairt_session* other = NULL;
  CHECK(uairt_session_create(model, &ctx, 1, &other) == UAIRT_OK);
  if (other) {
    size_t other_count = 0;
    int32_t* other_prompt = tokenize_all(model, "Once upon a time", 1, &other_count);
    CHECK(uairt_session_append(other, other_prompt, other_count) == UAIRT_OK);
    CHECK(uairt_session_position(session, &position) == UAIRT_OK && position == prompt_count);
    float* other_logits = malloc(vocab * sizeof(float));
    CHECK(uairt_session_logits(other, other_logits, vocab, &n) == UAIRT_OK);
    CHECK(memcmp(first, other_logits, vocab * sizeof(float)) != 0);
    CHECK(uairt_session_logits(session, logits, vocab, &n) == UAIRT_OK);
    CHECK(memcmp(first, logits, vocab * sizeof(float)) == 0);
    free(other_logits);
    free(other_prompt);
    uairt_session_destroy(other);
  }
  uairt_session_destroy(session);

  /* A prompt longer than the batch size (512) goes in through chunking. */
  uairt_option big = {"n_ctx", "1024"};
  CHECK(uairt_session_create(model, &big, 1, &session) == UAIRT_OK);
  if (session) {
    char* long_text = malloc(8192);
    long_text[0] = 0;
    for (int i = 0; i < 70; ++i) {
      strcat(long_text, "The quick brown fox jumps over the lazy dog. ");
    }
    size_t long_count = 0;
    int32_t* long_tokens = tokenize_all(model, long_text, 1, &long_count);
    CHECK(long_count > 512 && long_count < 1024);
    CHECK(uairt_session_append(session, long_tokens, long_count) == UAIRT_OK);
    CHECK(uairt_session_position(session, &position) == UAIRT_OK && position == long_count);
    CHECK(uairt_session_logits(session, logits, vocab, &n) == UAIRT_OK);
    CHECK(isfinite(logits[argmax(logits, n)]));

    /* The context is full after enough tokens: the failing call changes nothing. */
    int32_t* filler = malloc(1024 * sizeof(int32_t));
    for (size_t i = 0; i < 1024; ++i) {
      filler[i] = long_tokens[0];
    }
    CHECK(uairt_session_append(session, filler, 1024) == UAIRT_ERR_INVALID_ARGUMENT);
    CHECK(strstr(uairt_last_error(), "context full") != NULL);
    CHECK(uairt_session_position(session, &position) == UAIRT_OK && position == long_count);
    free(filler);
    free(long_tokens);
    free(long_text);
    uairt_session_destroy(session);
  }

  free(first);
  free(prompt);
  free(logits);
  uairt_model_destroy(model);
  uairt_engine_destroy(engine);
}

/* Loads a VLM with its projector and checks image input against a data URI of the same file. */
static void test_vision(const char* model_path, const char* mmproj, const char* image_path, const char* scratch_dir) {
  uairt_engine* engine = NULL;
  uairt_option opts[] = {{"n_gpu_layers", "0"}, {"mmproj", mmproj}};
  CHECK(uairt_engine_create("llamacpp", opts, 2, &engine) == UAIRT_OK);
  if (!engine) {
    return;
  }
  uairt_model_source source = {.struct_size = sizeof(source), .path = model_path};
  uairt_model* model = NULL;
  CHECK(uairt_model_load(engine, &source, &model) == UAIRT_OK);
  if (!model) {
    uairt_engine_destroy(engine);
    return;
  }

  collector_t a;
  uairt_option greedy[] = {{"max_tokens", "24"}, {"temperature", "0"}, {"image", image_path}};
  CHECK(complete_with(model, "Describe this image in one sentence.", greedy, 3, &a, 0) == UAIRT_OK);
  CHECK(a.text[0] != '\0');

  uairt_option tiny[] = {{"image", image_path}, {"n_ctx", "16"}};
  collector_t refused;
  CHECK(complete_with(model, "Describe this image.", tiny, 2, &refused, 0) == UAIRT_ERR_INVALID_ARGUMENT);

  /* A directory is not a readable image. */
  uairt_option dir_img = {"image", scratch_dir};
  CHECK(complete_with(model, "Describe this image.", &dir_img, 1, &refused, 0) == UAIRT_ERR_INVALID_ARGUMENT);

  /* The reserved marker is refused in the system message too. */
  uairt_option sys_marker[] = {{"image", image_path}, {"system", "you are <__media__>"}};
  CHECK(complete_with(model, "Describe this image.", sys_marker, 2, &refused, 0) == UAIRT_ERR_INVALID_ARGUMENT);

  /* A data URI of the same image gives the same answer at temperature 0. */
  FILE* f = fopen(image_path, "rb");
  if (f) {
    fseek(f, 0, SEEK_END);
    long size = ftell(f);
    rewind(f);
    unsigned char* bytes = malloc((size_t)size);
    if (bytes && fread(bytes, 1, (size_t)size, f) == (size_t)size) {
      static const char kAlphabet[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
      size_t b64_len = ((size_t)size + 2) / 3 * 4;
      char* b64 = malloc(b64_len + 1);
      if (b64) {
        size_t o = 0;
        for (long i = 0; i < size; i += 3) {
          unsigned long v = (unsigned long)bytes[i] << 16;
          if (i + 1 < size) {
            v |= (unsigned long)bytes[i + 1] << 8;
          }
          if (i + 2 < size) {
            v |= (unsigned long)bytes[i + 2];
          }
          b64[o++] = kAlphabet[(v >> 18) & 63];
          b64[o++] = kAlphabet[(v >> 12) & 63];
          b64[o++] = (i + 1 < size) ? kAlphabet[(v >> 6) & 63] : '=';
          b64[o++] = (i + 2 < size) ? kAlphabet[v & 63] : '=';
        }
        b64[o] = '\0';
        size_t prefix_len = strlen("data:image/jpeg;base64,");
        char* uri = malloc(prefix_len + o + 1);
        if (uri) {
          memcpy(uri, "data:image/jpeg;base64,", prefix_len);
          strcpy(uri + prefix_len, b64);
          uairt_option via_uri[] = {{"max_tokens", "24"}, {"temperature", "0"}, {"image", uri}};
          collector_t b;
          CHECK(complete_with(model, "Describe this image in one sentence.", via_uri, 3, &b, 0) == UAIRT_OK);
          CHECK(strcmp(a.text, b.text) == 0);
          free(uri);
        }
        free(b64);
      }
      free(bytes);
    } else {
      free(bytes);
    }
    fclose(f);
  }

  uairt_model_destroy(model);
  uairt_engine_destroy(engine);
}

/* argv[1] plugin, argv[2] a writable directory. */
/* argv[3] generative model (optional). argv[4] VLM model, argv[5] mmproj and argv[6] test image are the vision test. */
int main(int argc, char** argv) {
  if (argc < 3 || argc > 7) {
    fprintf(stderr, "usage: %s <plugin> <scratch directory> [model.gguf] [vlm_model.gguf] [mmproj.gguf] [image.jpeg]\n",
            argv[0]);
    return 2;
  }
  CHECK(uairt_load_backend_library(argv[1]) == UAIRT_OK);

  uairt_engine* engine = NULL;
  uairt_option unknown = {"no_such_option", "1"};
  CHECK(uairt_engine_create("llamacpp", &unknown, 1, &engine) == UAIRT_ERR_INVALID_ARGUMENT);
  uairt_option not_a_number = {"n_gpu_layers", "many"};
  CHECK(uairt_engine_create("llamacpp", &not_a_number, 1, &engine) == UAIRT_ERR_INVALID_ARGUMENT);
  uairt_option negative = {"n_gpu_layers", "-1"};
  CHECK(uairt_engine_create("llamacpp", &negative, 1, &engine) == UAIRT_ERR_INVALID_ARGUMENT);
  uairt_option empty_mmproj = {"mmproj", ""};
  CHECK(uairt_engine_create("llamacpp", &empty_mmproj, 1, &engine) == UAIRT_ERR_INVALID_ARGUMENT);
  uairt_option cpu = {"n_gpu_layers", "0"};
  CHECK(uairt_engine_create("llamacpp", &cpu, 1, &engine) == UAIRT_OK);

  char path[1024];
  uairt_model* model = NULL;
  uairt_model_source missing = {.struct_size = sizeof(missing), .path = "/nonexistent/model.gguf"};
  CHECK(uairt_model_load(engine, &missing, &model) == UAIRT_ERR_IO);
  CHECK(strstr(uairt_last_error(), "/nonexistent/model.gguf") != NULL);
  uint8_t bytes[4] = {1, 2, 3, 4};
  uairt_model_source memory = {.struct_size = sizeof(memory), .data = bytes, .size = sizeof(bytes)};
  CHECK(uairt_model_load(engine, &memory, &model) == UAIRT_ERR_UNSUPPORTED);
  CHECK(model == NULL);
  uairt_engine_destroy(engine);

  snprintf(path, sizeof(path), "%s/not_a_model.gguf", argv[2]);
  write_file(path, "this is plain text, not a GGUF file", 35);
  CHECK(try_load(path) == UAIRT_ERR_INCOMPATIBLE_MODEL);

  /* Valid magic and version, absurd counts and then garbage: a clean error, not a crash. */
  unsigned char corrupt[64] = {'G', 'G', 'U', 'F', 3, 0, 0, 0, 0xff, 0xff, 0xff, 0x7f, 0, 0, 0, 0,
                               0xff, 0xff, 0xff, 0x7f, 0, 0, 0, 0};
  memset(corrupt + 24, 0xa5, sizeof(corrupt) - 24);
  snprintf(path, sizeof(path), "%s/corrupt.gguf", argv[2]);
  write_file(path, corrupt, sizeof(corrupt));
  CHECK(try_load(path) == UAIRT_ERR_INCOMPATIBLE_MODEL);

  uairt_option empty_device = {"device", ""};
  CHECK(uairt_engine_create("llamacpp", &empty_device, 1, &engine) == UAIRT_ERR_INVALID_ARGUMENT);
  uairt_option no_device = {"device", "no_such_device"};
  CHECK(uairt_engine_create("llamacpp", &no_device, 1, &engine) == UAIRT_OK);
  snprintf(path, sizeof(path), "%s/not_a_model.gguf", argv[2]);
  uairt_model_source plain = {.struct_size = sizeof(plain), .path = path};
  CHECK(uairt_model_load(engine, &plain, &model) == UAIRT_ERR_INVALID_ARGUMENT);
  CHECK(strstr(uairt_last_error(), "no_such_device") != NULL);
  uairt_engine_destroy(engine);

  if (argc >= 4) {
    test_model(argv[3]);
  }
  if (argc >= 7) {
    test_vision(argv[4], argv[5], argv[6], argv[2]);
  }

  if (g_failures) {
    fprintf(stderr, "%d check(s) failed\n", g_failures);
    return 1;
  }
  puts("all checks passed");
  return 0;
}
