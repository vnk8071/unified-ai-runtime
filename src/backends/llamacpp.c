/* SPDX-License-Identifier: Apache-2.0 */
/*
 * llama.cpp backend (GGUF language models), built as a loadable plugin with llama.cpp linked statically and hidden.
 * A model has no tensors: it is used through sessions (see the session table below).
 */
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include <llama.h>
#include <mtmd-helper.h>
#include <mtmd.h>
#include <uairt/uairt_backend.h>

#include "common.h"

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <pthread.h>
#endif

#define OPTION_N_GPU_LAYERS "n_gpu_layers"
#define OPTION_DEVICE "device"
#define OPTION_MMPROJ "mmproj"
#define DEVICE_NAME_MAX 64
#define MMPROJ_PATH_MAX 4096

static const uairt_host_api* g_host;

#define fail(...) uairt_backend_fail(g_host, __VA_ARGS__)

typedef struct {
  int n_gpu_layers;
  char device[DEVICE_NAME_MAX]; /* empty: llama.cpp uses every device it finds */
  char* mmproj;                 /* malloc'd, NULL when no projector is configured */
} engine_t;

typedef struct {
  struct llama_model* model;
  const struct llama_vocab* vocab;
  int32_t n_vocab;
  int32_t n_ctx_train;
  mtmd_context* mtmd; /* NULL when the engine has no mmproj */
} model_t;

static void log_errors_only(enum ggml_log_level level, const char* text, void* user_data) {
  (void)user_data;
  if (level == GGML_LOG_LEVEL_ERROR) {
    fputs(text, stderr);
  }
}

static void init_llama(void) {
  llama_log_set(log_errors_only, NULL);
  mtmd_helper_log_set(log_errors_only, NULL);
  llama_backend_init();
}

#if defined(_WIN32)
static INIT_ONCE g_once = INIT_ONCE_STATIC_INIT;
static BOOL CALLBACK init_llama_once(PINIT_ONCE once, PVOID param, PVOID* context) {
  (void)once;
  (void)param;
  (void)context;
  init_llama();
  return TRUE;
}
static void ensure_llama(void) {
  InitOnceExecuteOnce(&g_once, init_llama_once, NULL, NULL);
}
#else
static pthread_once_t g_once = PTHREAD_ONCE_INIT;
static void ensure_llama(void) {
  pthread_once(&g_once, init_llama);
}
#endif

static uairt_status create_engine(const uairt_option* options, size_t num_options, void** out_engine) {
  engine_t* engine = calloc(1, sizeof(*engine));
  if (!engine) {
    return UAIRT_ERR_OUT_OF_MEMORY;
  }
  engine->n_gpu_layers = 99;
  for (size_t i = 0; i < num_options; ++i) {
    const char* value = options[i].value ? options[i].value : "";
    if (strcmp(options[i].key, OPTION_DEVICE) == 0) {
      if (!*value || strlen(value) >= sizeof(engine->device)) {
        fail("%s must be a device name of 1 to %d characters, got '%s'", OPTION_DEVICE, DEVICE_NAME_MAX - 1, value);
        free(engine);
        return UAIRT_ERR_INVALID_ARGUMENT;
      }
      memcpy(engine->device, value, strlen(value) + 1);
      continue;
    }
    if (strcmp(options[i].key, OPTION_MMPROJ) == 0) {
      if (!*value || strlen(value) >= MMPROJ_PATH_MAX) {
        fail("%s must be a path of 1 to %d characters", OPTION_MMPROJ, MMPROJ_PATH_MAX - 1);
        free(engine);
        return UAIRT_ERR_INVALID_ARGUMENT;
      }
      engine->mmproj = malloc(strlen(value) + 1);
      if (!engine->mmproj) {
        free(engine);
        return UAIRT_ERR_OUT_OF_MEMORY;
      }
      memcpy(engine->mmproj, value, strlen(value) + 1);
      continue;
    }
    if (strcmp(options[i].key, OPTION_N_GPU_LAYERS) != 0) {
      fail("unknown option '%s'", options[i].key);
      free(engine);
      return UAIRT_ERR_INVALID_ARGUMENT;
    }
    char* end = NULL;
    errno = 0;
    long layers = strtol(value, &end, 10);
    if (end == value || *end || errno || layers < 0 || layers > INT_MAX) {
      fail("%s must be a non-negative integer, got '%s'", OPTION_N_GPU_LAYERS, value);
      free(engine);
      return UAIRT_ERR_INVALID_ARGUMENT;
    }
    engine->n_gpu_layers = (int)layers;
  }
  ensure_llama();
  *out_engine = engine;
  return UAIRT_OK;
}

static void destroy_engine(void* engine) {
  engine_t* e = engine;
  free(e->mmproj);
  free(e);
}

/* Returns OK when `path` exists and is a regular file; else sets the error and returns a status. */
static uairt_status check_regular_file(const char* path, const char* not_found) {
#if defined(_WIN32)
  struct _stat st;
  if (_stat(path, &st) != 0) {
    fail(not_found, path);
    return UAIRT_ERR_IO;
  }
  if ((st.st_mode & _S_IFMT) != _S_IFREG) {
    fail("'%s' is not a regular file", path);
    return UAIRT_ERR_INVALID_ARGUMENT;
  }
#else
  struct stat st;
  if (stat(path, &st) != 0) {
    fail(not_found, path);
    return UAIRT_ERR_IO;
  }
  if (!S_ISREG(st.st_mode)) {
    fail("'%s' is not a regular file", path);
    return UAIRT_ERR_INVALID_ARGUMENT;
  }
#endif
  return UAIRT_OK;
}

static uairt_status load_model(void* engine_handle, const uairt_model_source* source, void** out_model) {
  const engine_t* engine = engine_handle;
  if (!source->path) {
    fail("llamacpp loads models from a path, not from memory");
    return UAIRT_ERR_UNSUPPORTED;
  }
  FILE* file = fopen(source->path, "rb");
  if (!file) {
    fail("cannot open model '%s'", source->path);
    return UAIRT_ERR_IO;
  }
  fclose(file);

  model_t* model = calloc(1, sizeof(*model));
  if (!model) {
    return UAIRT_ERR_OUT_OF_MEMORY;
  }
  struct llama_model_params params = llama_model_default_params();
  params.n_gpu_layers = engine->n_gpu_layers;
  ggml_backend_dev_t devices[2] = {NULL, NULL};
  if (engine->device[0]) {
    devices[0] = ggml_backend_dev_by_name(engine->device);
    if (!devices[0]) {
      fail("no llama.cpp device named '%s' in this build", engine->device);
      free(model);
      return UAIRT_ERR_INVALID_ARGUMENT;
    }
    params.devices = devices;
  }
  model->model = llama_model_load_from_file(source->path, params);
  if (!model->model) {
    fail("cannot load '%s' as a GGUF model", source->path);
    free(model);
    return UAIRT_ERR_INCOMPATIBLE_MODEL;
  }
  model->vocab = llama_model_get_vocab(model->model);
  model->n_vocab = llama_vocab_n_tokens(model->vocab);
  model->n_ctx_train = llama_model_n_ctx_train(model->model);
  if (engine->mmproj) {
    uairt_status mstatus = check_regular_file(engine->mmproj, "cannot open mmproj '%s'");
    if (mstatus != UAIRT_OK) {
      llama_model_free(model->model);
      free(model);
      return mstatus;
    }
    FILE* proj = fopen(engine->mmproj, "rb");
    if (!proj) {
      fail("cannot open mmproj '%s'", engine->mmproj);
      llama_model_free(model->model);
      free(model);
      return UAIRT_ERR_IO;
    }
    fclose(proj);
    struct mtmd_context_params mp = mtmd_context_params_default();
    mp.use_gpu = engine->n_gpu_layers > 0;
    mp.print_timings = false;
    mp.warmup = false;
    if (engine->device[0]) {
      mp.device = devices[0];
    }
    model->mtmd = mtmd_init_from_file(engine->mmproj, model->model, mp);
    if (!model->mtmd) {
      fail("cannot load '%s' as a projector for this model", engine->mmproj);
      llama_model_free(model->model);
      free(model);
      return UAIRT_ERR_INCOMPATIBLE_MODEL;
    }
  }
  *out_model = model;
  return UAIRT_OK;
}

static void destroy_model(void* handle) {
  model_t* model = handle;
  if (model->mtmd) {
    mtmd_free(model->mtmd);
  }
  llama_model_free(model->model);
  free(model);
}

static size_t num_io(const void* model) {
  (void)model;
  return 0;
}

static uairt_status io_info(const void* model, size_t index, uairt_tensor* out) {
  (void)model;
  (void)index;
  (void)out;
  fail("llamacpp models have no tensors; use a session");
  return UAIRT_ERR_INVALID_ARGUMENT;
}

static uairt_status run(void* model, const uairt_tensor* in, size_t n_in, uairt_tensor* out, size_t n_out) {
  (void)model;
  (void)in;
  (void)n_in;
  (void)out;
  (void)n_out;
  fail("llamacpp models run through sessions (uairt_session_create), not uairt_model_run");
  return UAIRT_ERR_UNSUPPORTED;
}

typedef struct {
  struct llama_context* ctx;
  const model_t* model;
  uint32_t n_ctx;
  uint32_t n_batch;
  size_t pos;
} session_t;

static bool valid_tokens(const model_t* model, const int32_t* tokens, size_t count) {
  for (size_t i = 0; i < count; ++i) {
    if (tokens[i] < 0 || tokens[i] >= model->n_vocab) {
      fail("token id %d is outside the vocabulary (0..%d)", tokens[i], model->n_vocab - 1);
      return false;
    }
  }
  return true;
}

static uairt_status vocab_size(const void* handle, size_t* out_size) {
  *out_size = (size_t)((const model_t*)handle)->n_vocab;
  return UAIRT_OK;
}

static uairt_status tokenize(
    const void* handle,
    const char* text,
    size_t text_len,
    int add_special,
    int32_t* tokens,
    size_t capacity,
    size_t* out_count) {
  const model_t* model = handle;
  if (text_len > INT32_MAX || capacity > INT32_MAX) {
    fail("text or buffer is too large");
    return UAIRT_ERR_INVALID_ARGUMENT;
  }
  int32_t n = llama_tokenize(
      model->vocab, text, (int32_t)text_len, tokens, (int32_t)capacity, add_special != 0, true);
  if (n == INT32_MIN) {
    fail("text is too large to tokenize");
    return UAIRT_ERR_INVALID_ARGUMENT;
  }
  if (n < 0) {
    *out_count = (size_t)(-(int64_t)n);
    fail("token buffer too small: %zu tokens needed", *out_count);
    return UAIRT_ERR_INVALID_ARGUMENT;
  }
  *out_count = (size_t)n;
  return UAIRT_OK;
}

static int is_end_of_generation(const void* handle, int32_t token) {
  const model_t* model = handle;
  return token >= 0 && token < model->n_vocab && llama_vocab_is_eog(model->vocab, token);
}

static uairt_status detokenize(
    const void* handle,
    const int32_t* tokens,
    size_t count,
    char* out,
    size_t capacity,
    size_t* out_nbytes) {
  const model_t* model = handle;
  if (count > INT32_MAX || capacity > INT32_MAX) {
    fail("token list or buffer is too large");
    return UAIRT_ERR_INVALID_ARGUMENT;
  }
  if (!valid_tokens(model, tokens, count)) {
    return UAIRT_ERR_INVALID_ARGUMENT;
  }
  int32_t n = llama_detokenize(model->vocab, tokens, (int32_t)count, out, (int32_t)capacity, false, true);
  if (n < 0) {
    *out_nbytes = (size_t)(-(int64_t)n);
    fail("text buffer too small: %zu bytes needed", *out_nbytes);
    return UAIRT_ERR_INVALID_ARGUMENT;
  }
  *out_nbytes = (size_t)n;
  return UAIRT_OK;
}

static uairt_status create_session_ctx(const model_t* model, uint32_t n_ctx, uint32_t n_batch, session_t** out_session) {
  session_t* session = calloc(1, sizeof(*session));
  if (!session) {
    return UAIRT_ERR_OUT_OF_MEMORY;
  }
  struct llama_context_params params = llama_context_default_params();
  params.n_ctx = n_ctx;
  params.n_batch = n_batch;
  params.n_ubatch = n_batch;
  params.no_perf = true;
  session->ctx = llama_init_from_model(model->model, params);
  if (!session->ctx) {
    fail("cannot create a llama.cpp context with n_ctx=%u (out of memory?)", n_ctx);
    free(session);
    return UAIRT_ERR_OUT_OF_MEMORY;
  }
  session->model = model;
  session->n_ctx = params.n_ctx;
  session->n_batch = params.n_batch;
  *out_session = session;
  return UAIRT_OK;
}

static uairt_status create_session(
    void* model_handle,
    const uairt_option* options,
    size_t num_options,
    void** out_session) {
  const model_t* model = model_handle;
  unsigned long n_ctx = 2048;
  for (size_t i = 0; i < num_options; ++i) {
    if (strcmp(options[i].key, "n_ctx") != 0) {
      fail("unknown session option '%s'", options[i].key);
      return UAIRT_ERR_INVALID_ARGUMENT;
    }
    const char* value = options[i].value ? options[i].value : "";
    char* end = NULL;
    errno = 0;
    n_ctx = strtoul(value, &end, 10);
    if (end == value || *end || errno || n_ctx < 1 || n_ctx > INT32_MAX) {
      fail("n_ctx must be a positive integer, got '%s'", value);
      return UAIRT_ERR_INVALID_ARGUMENT;
    }
  }
  if (model->n_ctx_train > 0 && n_ctx > (unsigned long)model->n_ctx_train) {
    n_ctx = (unsigned long)model->n_ctx_train;
  }
  uint32_t n_batch = n_ctx < 512 ? (uint32_t)n_ctx : 512;
  return create_session_ctx(model, (uint32_t)n_ctx, n_batch, (session_t**)out_session);
}

static void destroy_session(void* handle) {
  session_t* session = handle;
  llama_free(session->ctx);
  free(session);
}

static uairt_status append(void* handle, const int32_t* tokens, size_t count) {
  session_t* session = handle;
  if (count == 0) {
    return UAIRT_OK;
  }
  if (!valid_tokens(session->model, tokens, count)) {
    return UAIRT_ERR_INVALID_ARGUMENT;
  }
  if (count > session->n_ctx - session->pos) {
    fail("context full: %zu tokens in a context of %u, cannot add %zu", session->pos, session->n_ctx, count);
    return UAIRT_ERR_INVALID_ARGUMENT;
  }
  int32_t chunk[512];
  for (size_t done = 0; done < count;) {
    size_t n = count - done < session->n_batch ? count - done : session->n_batch;
    memcpy(chunk, tokens + done, n * sizeof(int32_t));
    int result = llama_decode(session->ctx, llama_batch_get_one(chunk, (int32_t)n));
    if (result != 0) {
      llama_memory_clear(llama_get_memory(session->ctx), true);
      session->pos = 0;
      fail("llama_decode failed (%d); the session was reset", result);
      return UAIRT_ERR_RUNTIME;
    }
    done += n;
    session->pos += n;
  }
  return UAIRT_OK;
}

static uairt_status logits(const void* handle, float* out, size_t capacity, size_t* out_count) {
  const session_t* session = handle;
  size_t n = (size_t)session->model->n_vocab;
  *out_count = n;
  if (session->pos == 0) {
    fail("no tokens have been appended");
    return UAIRT_ERR_INVALID_ARGUMENT;
  }
  if (capacity < n) {
    fail("logits buffer too small: %zu values needed", n);
    return UAIRT_ERR_INVALID_ARGUMENT;
  }
  const float* values = llama_get_logits_ith(session->ctx, -1);
  if (!values) {
    fail("llama.cpp returned no logits");
    return UAIRT_ERR_RUNTIME;
  }
  memcpy(out, values, n * sizeof(float));
  return UAIRT_OK;
}

static uairt_status position(const void* handle, size_t* out_position) {
  *out_position = ((const session_t*)handle)->pos;
  return UAIRT_OK;
}

static uairt_status reset(void* handle) {
  session_t* session = handle;
  llama_memory_clear(llama_get_memory(session->ctx), true);
  session->pos = 0;
  return UAIRT_OK;
}

#define OPTION_MAX_TOKENS "max_tokens"
#define OPTION_TEMPERATURE "temperature"
#define OPTION_TOP_P "top_p"
#define OPTION_SEED "seed"
#define OPTION_SYSTEM "system"
#define OPTION_N_CTX "n_ctx"
#define OPTION_IMAGE "image"
#define OPTION_AUDIO "audio"
#define COMPLETE_N_CTX 2048
#define MEDIA_MAX 16
#define MEDIA_FILE_MAX (20u << 20) /* 20 MiB */

typedef struct {
  int kind; /* 0 image, 1 audio */
  const char* value;
} media_t;

typedef struct {
  const char* system;
  long max_tokens; /* 0: until the context is full */
  float temperature;
  float top_p; /* 1: off */
  uint32_t seed;
  bool has_seed;
  long n_ctx; /* 0: default */
  media_t media[MEDIA_MAX];
  size_t n_media;
} complete_options_t;

static bool parse_number(const char* text, double min, double max, double* out) {
  char* end = NULL;
  errno = 0;
  double value = strtod(text, &end);
  if (end == text || *end || errno || !(value >= min && value <= max)) {
    return false;
  }
  *out = value;
  return true;
}

static uairt_status parse_complete_options(const uairt_option* options, size_t num_options, complete_options_t* out) {
  *out = (complete_options_t){.top_p = 1.0f};
  for (size_t i = 0; i < num_options; ++i) {
    const char* key = options[i].key;
    const char* value = options[i].value ? options[i].value : "";
    double number = 0;
    bool ok = true;
    if (strcmp(key, OPTION_SYSTEM) == 0) {
      out->system = value;
    } else if (strcmp(key, OPTION_MAX_TOKENS) == 0) {
      ok = parse_number(value, 1, INT_MAX, &number) && number == (long)number;
      out->max_tokens = (long)number;
    } else if (strcmp(key, OPTION_SEED) == 0) {
      ok = parse_number(value, 0, INT_MAX, &number) && number == (long)number;
      out->seed = (uint32_t)number;
      out->has_seed = ok;
    } else if (strcmp(key, OPTION_TEMPERATURE) == 0) {
      ok = parse_number(value, 0, 2, &number);
      out->temperature = (float)number;
    } else if (strcmp(key, OPTION_TOP_P) == 0) {
      ok = parse_number(value, 0, 1, &number) && number > 0;
      out->top_p = (float)number;
    } else if (strcmp(key, OPTION_IMAGE) == 0 || strcmp(key, OPTION_AUDIO) == 0) {
      if (out->n_media >= MEDIA_MAX) {
        fail("at most %d image and audio inputs", MEDIA_MAX);
        return UAIRT_ERR_INVALID_ARGUMENT;
      }
      if (!value[0]) {
        fail("%s must not be empty", key);
        return UAIRT_ERR_INVALID_ARGUMENT;
      }
      out->media[out->n_media].kind = strcmp(key, OPTION_AUDIO) == 0 ? 1 : 0;
      out->media[out->n_media].value = value;
      ++out->n_media;
    } else if (strcmp(key, OPTION_N_CTX) == 0) {
      ok = parse_number(value, 1, INT_MAX, &number) && number == (long)number;
      out->n_ctx = (long)number;
    } else {
      fail("unknown option '%s'", key);
      return UAIRT_ERR_INVALID_ARGUMENT;
    }
    if (!ok) {
      fail("invalid value '%s' for option '%s'", value, key);
      return UAIRT_ERR_INVALID_ARGUMENT;
    }
  }
  return UAIRT_OK;
}

/*
 * The text the model sees: the system and user messages through the model's own chat template, or the plain prompt for
 * a model that has none (a base model). A template that llama.cpp cannot apply is an error, not a silent fallback.
 * `*templated` tells the caller whether the text already carries its special tokens.
 */
static uairt_status build_prompt(
    const model_t* model,
    const char* prompt,
    const char* system,
    char** out_text,
    bool* templated) {
  const char* tmpl = llama_model_chat_template(model->model, NULL);
  if (!tmpl) {
    size_t system_len = system && *system ? strlen(system) + 2 : 0;
    char* text = malloc(system_len + strlen(prompt) + 1);
    if (!text) {
      return UAIRT_ERR_OUT_OF_MEMORY;
    }
    text[0] = '\0';
    if (system_len) {
      strcpy(text, system);
      strcat(text, "\n\n");
    }
    strcat(text, prompt);
    *out_text = text;
    *templated = false;
    return UAIRT_OK;
  }
  struct llama_chat_message messages[2];
  size_t count = 0;
  if (system && *system) {
    messages[count++] = (struct llama_chat_message){"system", system};
  }
  messages[count++] = (struct llama_chat_message){"user", prompt};
  size_t capacity = 2 * (strlen(prompt) + (system ? strlen(system) : 0)) + 1024;
  char* text = malloc(capacity);
  if (!text) {
    return UAIRT_ERR_OUT_OF_MEMORY;
  }
  int32_t n = llama_chat_apply_template(tmpl, messages, count, true, text, (int32_t)capacity);
  if (n > (int32_t)capacity) {
    char* grown = realloc(text, (size_t)n + 1);
    if (!grown) {
      free(text);
      return UAIRT_ERR_OUT_OF_MEMORY;
    }
    text = grown;
    n = llama_chat_apply_template(tmpl, messages, count, true, text, n + 1);
  }
  if (n < 0) {
    free(text);
    fail("llama.cpp cannot apply this model's chat template; use sessions with a prompt you format yourself");
    return UAIRT_ERR_UNSUPPORTED;
  }
  text[n] = '\0';
  *out_text = text;
  *templated = true;
  return UAIRT_OK;
}

/* ASCII case-insensitive comparison of the file extension after the last dot. */
static bool ext_is(const char* value, const char* ext) {
  const char* dot = strrchr(value, '.');
  if (!dot) {
    return false;
  }
  const char* a = dot + 1;
  while (*a && *ext) {
    char ca = *a;
    char cb = *ext;
    if (ca >= 'A' && ca <= 'Z') {
      ca = (char)(ca - 'A' + 'a');
    }
    if (cb >= 'A' && cb <= 'Z') {
      cb = (char)(cb - 'A' + 'a');
    }
    if (ca != cb) {
      return false;
    }
    ++a;
    ++ext;
  }
  return *a == '\0' && *ext == '\0';
}

/* Syntax check only: no filesystem access and no projector. Runs before the mmproj check. */
static uairt_status check_media_value(int kind, const char* value) {
  if (kind == 0) {
    if (strncmp(value, "http://", 7) == 0 || strncmp(value, "https://", 8) == 0) {
      fail("llamacpp reads local files only; download the image first");
      return UAIRT_ERR_INVALID_ARGUMENT;
    }
    return UAIRT_OK;
  }
  if (!ext_is(value, "wav") && !ext_is(value, "mp3") && !ext_is(value, "flac")) {
    fail("audio '%s': use a .wav, .mp3 or .flac file", value);
    return UAIRT_ERR_INVALID_ARGUMENT;
  }
  return UAIRT_OK;
}

static uairt_status read_media_file(const char* path, unsigned char** out, size_t* out_len) {
  uairt_status status = check_regular_file(path, "cannot read '%s'");
  if (status != UAIRT_OK) {
    return status;
  }
  FILE* file = fopen(path, "rb");
  if (!file) {
    fail("cannot read '%s'", path);
    return UAIRT_ERR_IO;
  }
  if (fseek(file, 0, SEEK_END) != 0) {
    fclose(file);
    fail("cannot read '%s'", path);
    return UAIRT_ERR_IO;
  }
  long size = ftell(file);
  if (size < 0) {
    fclose(file);
    fail("cannot read '%s'", path);
    return UAIRT_ERR_IO;
  }
  if ((unsigned long)size > MEDIA_FILE_MAX) {
    fclose(file);
    fail("'%s' is larger than 20 MiB", path);
    return UAIRT_ERR_INVALID_ARGUMENT;
  }
  rewind(file);
  unsigned char* data = malloc((size_t)size ? (size_t)size : 1);
  if (!data) {
    fclose(file);
    return UAIRT_ERR_OUT_OF_MEMORY;
  }
  if (fread(data, 1, (size_t)size, file) != (size_t)size) {
    fclose(file);
    free(data);
    fail("cannot read '%s'", path);
    return UAIRT_ERR_IO;
  }
  fclose(file);
  *out = data;
  *out_len = (size_t)size;
  return UAIRT_OK;
}

static int base64_value(char c) {
  if (c >= 'A' && c <= 'Z') {
    return c - 'A';
  }
  if (c >= 'a' && c <= 'z') {
    return c - 'a' + 26;
  }
  if (c >= '0' && c <= '9') {
    return c - '0' + 52;
  }
  if (c == '+') {
    return 62;
  }
  if (c == '/') {
    return 63;
  }
  return -1;
}

/* Strict standard base64 decoder: standard alphabet, '=' padding only at the very end. */
static uairt_status base64_decode(const char* in, size_t len, unsigned char** out, size_t* out_len) {
  if (len % 4 != 0) {
    fail("invalid base64 in image data URI");
    return UAIRT_ERR_INVALID_ARGUMENT;
  }
  size_t pad = 0;
  if (len > 0 && in[len - 1] == '=') {
    ++pad;
  }
  if (len > 1 && in[len - 2] == '=') {
    ++pad;
  }
  size_t n = (len / 4) * 3 - pad;
  if (n > MEDIA_FILE_MAX) {
    fail("the image data URI is larger than 20 MiB");
    return UAIRT_ERR_INVALID_ARGUMENT;
  }
  unsigned char* data = malloc(n ? n : 1);
  if (!data) {
    return UAIRT_ERR_OUT_OF_MEMORY;
  }
  size_t o = 0;
  for (size_t i = 0; i < len; i += 4) {
    int v[4] = {0, 0, 0, 0};
    for (int j = 0; j < 4; ++j) {
      char c = in[i + j];
      if (c == '=') {
        if (i + 4 != len || j < 2) {
          free(data);
          fail("invalid base64 in image data URI");
          return UAIRT_ERR_INVALID_ARGUMENT;
        }
        v[j] = -1;
      } else {
        v[j] = base64_value(c);
        if (v[j] < 0) {
          free(data);
          fail("invalid base64 in image data URI");
          return UAIRT_ERR_INVALID_ARGUMENT;
        }
      }
    }
    if (v[2] == -1 && v[3] != -1) {
      free(data);
      fail("invalid base64 in image data URI");
      return UAIRT_ERR_INVALID_ARGUMENT;
    }
    unsigned long b = ((unsigned long)(v[0] & 0x3F) << 18) | ((unsigned long)(v[1] & 0x3F) << 12) |
                     ((unsigned long)(v[2] & 0x3F) << 6) | (unsigned long)(v[3] & 0x3F);
    if (o < n) {
      data[o++] = (unsigned char)((b >> 16) & 0xFF);
    }
    if (o < n) {
      data[o++] = (unsigned char)((b >> 8) & 0xFF);
    }
    if (o < n) {
      data[o++] = (unsigned char)(b & 0xFF);
    }
  }
  *out = data;
  *out_len = n;
  return UAIRT_OK;
}

static bool is_image_data_uri(const char* value) {
  return strncmp(value, "data:image/", 11) == 0 && strstr(value, ";base64,") != NULL;
}

/* Reads and decodes one media value into a bitmap; the value already passed check_media_value. */
static uairt_status load_media(const model_t* model, int kind, const char* value, mtmd_bitmap** out_bitmap) {
  unsigned char* buf = NULL;
  size_t len = 0;
  bool from_uri = false;
  uairt_status status;
  if (kind == 0 && is_image_data_uri(value)) {
    const char* b64 = strstr(value, ";base64,") + strlen(";base64,");
    status = base64_decode(b64, strlen(b64), &buf, &len);
    if (status != UAIRT_OK) {
      return status;
    }
    from_uri = true;
  } else {
    status = read_media_file(value, &buf, &len);
    if (status != UAIRT_OK) {
      return status;
    }
  }
  struct mtmd_helper_bitmap_wrapper w =
      mtmd_helper_bitmap_init_from_buf(model->mtmd, buf, len, false, mtmd_helper_init_opt_default());
  free(buf);
  if (!w.bitmap) {
    if (from_uri) {
      fail("cannot decode the image data URI");
    } else {
      fail("cannot decode '%s' as an image or audio file", value);
    }
    return UAIRT_ERR_INVALID_ARGUMENT;
  }
  if (w.video_ctx) {
    mtmd_helper_video_free(w.video_ctx);
    mtmd_bitmap_free(w.bitmap);
    fail("video input is not supported");
    return UAIRT_ERR_UNSUPPORTED;
  }
  bool is_audio = mtmd_bitmap_is_audio(w.bitmap);
  if (kind == 0 && is_audio) {
    mtmd_bitmap_free(w.bitmap);
    fail("'%s' is audio; pass it as audio", value);
    return UAIRT_ERR_INVALID_ARGUMENT;
  }
  if (kind == 1 && !is_audio) {
    mtmd_bitmap_free(w.bitmap);
    fail("'%s' is an image; pass it as image", value);
    return UAIRT_ERR_INVALID_ARGUMENT;
  }
  *out_bitmap = w.bitmap;
  return UAIRT_OK;
}

/* Length of the longest prefix of `bytes` that does not end inside a UTF-8 character. */
static size_t utf8_complete_prefix(const char* bytes, size_t len) {
  size_t back = 0;
  while (back < len && back < 3 && ((unsigned char)bytes[len - 1 - back] & 0xC0) == 0x80) {
    ++back;
  }
  if (back == len) {
    return len;
  }
  unsigned char lead = (unsigned char)bytes[len - 1 - back];
  size_t need = lead >= 0xF0 ? 4 : lead >= 0xE0 ? 3 : lead >= 0xC0 ? 2 : 1;
  return back + 1 < need ? len - 1 - back : len;
}

static uairt_status complete(
    void* handle,
    const char* prompt,
    const uairt_option* options,
    size_t num_options,
    uairt_text_callback callback,
    void* user_data) {
  const model_t* model = handle;
  complete_options_t opts;
  uairt_status status = parse_complete_options(options, num_options, &opts);
  if (status != UAIRT_OK) {
    return status;
  }

  char* text = NULL;
  bool templated = false;
  char* media_prompt = NULL;
  int32_t* tokens = NULL;
  void* session_handle = NULL;
  struct llama_sampler* sampler = NULL;
  char* pending = NULL;
  mtmd_input_chunks* chunks = NULL;
  mtmd_bitmap* bitmaps[MEDIA_MAX];
  size_t n_loaded = 0;
  bool has_media = opts.n_media > 0;
  size_t needed = 0;
  size_t max_chunk = 0;

  if (has_media) {
    const char* marker = mtmd_default_marker();
    if (strstr(prompt, marker) != NULL) {
      fail("the prompt contains the reserved marker '%s'", marker);
      status = UAIRT_ERR_INVALID_ARGUMENT;
      goto done;
    }
    if (opts.system && strstr(opts.system, marker) != NULL) {
      fail("the system message contains the reserved marker '%s'", marker);
      status = UAIRT_ERR_INVALID_ARGUMENT;
      goto done;
    }
    for (size_t i = 0; i < opts.n_media; ++i) {
      status = check_media_value(opts.media[i].kind, opts.media[i].value);
      if (status != UAIRT_OK) {
        goto done;
      }
    }
    if (!model->mtmd) {
      fail("image and audio need the engine option mmproj=<projector .gguf>");
      status = UAIRT_ERR_UNSUPPORTED;
      goto done;
    }
    for (size_t i = 0; i < opts.n_media; ++i) {
      bool is_audio = opts.media[i].kind == 1;
      if (is_audio && !mtmd_support_audio(model->mtmd)) {
        fail("this projector does not take audio");
        status = UAIRT_ERR_UNSUPPORTED;
        goto done;
      }
      if (!is_audio && !mtmd_support_vision(model->mtmd)) {
        fail("this projector does not take images");
        status = UAIRT_ERR_UNSUPPORTED;
        goto done;
      }
    }
    for (size_t i = 0; i < opts.n_media; ++i) {
      status = load_media(model, opts.media[i].kind, opts.media[i].value, &bitmaps[i]);
      if (status != UAIRT_OK) {
        goto done;
      }
      n_loaded = i + 1;
    }
    /* One marker per media input, directly before the prompt, like llama-mtmd-cli. */
    size_t marker_len = strlen(marker);
    size_t prompt_len = strlen(prompt);
    media_prompt = malloc(opts.n_media * marker_len + prompt_len + 1);
    if (!media_prompt) {
      status = UAIRT_ERR_OUT_OF_MEMORY;
      goto done;
    }
    char* p = media_prompt;
    for (size_t i = 0; i < opts.n_media; ++i) {
      memcpy(p, marker, marker_len);
      p += marker_len;
    }
    memcpy(p, prompt, prompt_len + 1);
    prompt = media_prompt;
  }

  status = build_prompt(model, prompt, opts.system, &text, &templated);
  if (status != UAIRT_OK) {
    goto done;
  }

  if (has_media) {
    chunks = mtmd_input_chunks_init();
    if (!chunks) {
      status = UAIRT_ERR_OUT_OF_MEMORY;
      goto done;
    }
    mtmd_input_text t = {text, strlen(text), !templated, true};
    int32_t res = mtmd_tokenize(model->mtmd, chunks, &t, (const mtmd_bitmap* const*)bitmaps, opts.n_media);
    if (res == 1) {
      fail("the number of media markers does not match the media");
      status = UAIRT_ERR_INVALID_ARGUMENT;
      goto done;
    }
    if (res == 2) {
      fail("could not preprocess the media");
      status = UAIRT_ERR_INVALID_ARGUMENT;
      goto done;
    }
    if (res != 0) {
      fail("mtmd_tokenize failed (%d)", res);
      status = UAIRT_ERR_INVALID_ARGUMENT;
      goto done;
    }
    needed = mtmd_helper_get_n_tokens(chunks);
    size_t n_chunks = mtmd_input_chunks_size(chunks);
    for (size_t ci = 0; ci < n_chunks; ++ci) {
      const mtmd_input_chunk* chunk = mtmd_input_chunks_get(chunks, ci);
      size_t ct = mtmd_input_chunk_get_n_tokens(chunk);
      if (ct > max_chunk) {
        max_chunk = ct;
      }
    }
  } else {
    size_t text_len = strlen(text);
    if (text_len > INT32_MAX) {
      fail("prompt is too large");
      status = UAIRT_ERR_INVALID_ARGUMENT;
      goto done;
    }
    int32_t n = -llama_tokenize(model->vocab, text, (int32_t)text_len, NULL, 0, !templated, true);
    if (n <= 0) {
      fail("cannot tokenize the prompt");
      status = UAIRT_ERR_INVALID_ARGUMENT;
      goto done;
    }
    tokens = malloc((size_t)n * sizeof(*tokens));
    if (!tokens) {
      status = UAIRT_ERR_OUT_OF_MEMORY;
      goto done;
    }
    if (llama_tokenize(model->vocab, text, (int32_t)text_len, tokens, n, !templated, true) != n) {
      fail("cannot tokenize the prompt");
      status = UAIRT_ERR_RUNTIME;
      goto done;
    }
    needed = (size_t)n;
  }

  /* Context size: the n_ctx option, else max(2048, needed + generation), capped at n_ctx_train. */
  uint32_t n_ctx;
  if (opts.n_ctx > 0) {
    n_ctx = (uint32_t)opts.n_ctx;
  } else {
    size_t gen = opts.max_tokens ? (size_t)opts.max_tokens : 256;
    size_t want = needed + gen;
    n_ctx = want > COMPLETE_N_CTX ? (uint32_t)want : COMPLETE_N_CTX;
  }
  if (model->n_ctx_train > 0 && n_ctx > (uint32_t)model->n_ctx_train) {
    n_ctx = (uint32_t)model->n_ctx_train;
  }
  if (needed >= (size_t)n_ctx) {
    fail("the prompt is %zu tokens and the context holds %u; shorten it", needed, n_ctx);
    status = UAIRT_ERR_INVALID_ARGUMENT;
    goto done;
  }

  /* Media sessions need a ubatch that covers the largest media chunk for non-causal projectors. */
  uint32_t n_batch;
  if (has_media) {
    size_t want = max_chunk > 2048 ? max_chunk : 2048;
    n_batch = want < n_ctx ? (uint32_t)want : n_ctx;
  } else {
    n_batch = n_ctx < 512 ? n_ctx : 512;
  }
  status = create_session_ctx(model, n_ctx, n_batch, (session_t**)&session_handle);
  if (status != UAIRT_OK) {
    goto done;
  }
  session_t* session = session_handle;
  size_t budget = n_ctx - needed;
  if (opts.max_tokens && (size_t)opts.max_tokens < budget) {
    budget = (size_t)opts.max_tokens;
  }

  struct llama_sampler_chain_params chain_params = llama_sampler_chain_default_params();
  chain_params.no_perf = true;
  sampler = llama_sampler_chain_init(chain_params);
  if (!sampler) {
    status = UAIRT_ERR_OUT_OF_MEMORY;
    goto done;
  }
  if (opts.temperature > 0) {
    if (opts.top_p < 1.0f) {
      llama_sampler_chain_add(sampler, llama_sampler_init_top_p(opts.top_p, 1));
    }
    llama_sampler_chain_add(sampler, llama_sampler_init_temp(opts.temperature));
    llama_sampler_chain_add(sampler, llama_sampler_init_dist(opts.has_seed ? opts.seed : LLAMA_DEFAULT_SEED));
  } else {
    llama_sampler_chain_add(sampler, llama_sampler_init_greedy());
  }

  if (has_media) {
    llama_pos new_pos = 0;
    int32_t ev = mtmd_helper_eval_chunks(model->mtmd, session->ctx, chunks, 0, 0, (int32_t)session->n_batch, true, &new_pos);
    if (ev != 0) {
      llama_memory_clear(llama_get_memory(session->ctx), true);
      session->pos = 0;
      fail("llama.cpp could not process the image or audio (%d)", ev);
      status = UAIRT_ERR_RUNTIME;
      goto done;
    }
    session->pos = (size_t)new_pos;
  } else {
    status = append(session, tokens, needed);
    if (status != UAIRT_OK) {
      goto done;
    }
  }

  size_t pending_len = 0;
  size_t pending_cap = 64;
  pending = malloc(pending_cap);
  if (!pending) {
    status = UAIRT_ERR_OUT_OF_MEMORY;
    goto done;
  }
  for (size_t produced = 0; produced < budget; ++produced) {
    llama_token token = llama_sampler_sample(sampler, session->ctx, -1);
    if (llama_vocab_is_eog(model->vocab, token)) {
      break;
    }
    char piece[256];
    int32_t n = llama_token_to_piece(model->vocab, token, piece, sizeof(piece), 0, false);
    if (n < 0) {
      fail("a token is longer than %zu bytes", sizeof(piece));
      status = UAIRT_ERR_RUNTIME;
      goto done;
    }
    if (pending_len + (size_t)n > pending_cap) {
      pending_cap = (pending_len + (size_t)n) * 2;
      char* grown = realloc(pending, pending_cap);
      if (!grown) {
        status = UAIRT_ERR_OUT_OF_MEMORY;
        goto done;
      }
      pending = grown;
    }
    memcpy(pending + pending_len, piece, (size_t)n);
    pending_len += (size_t)n;
    size_t ready = utf8_complete_prefix(pending, pending_len);
    if (ready && callback(pending, ready, user_data) != 0) {
      goto done;
    }
    memmove(pending, pending + ready, pending_len - ready);
    pending_len -= ready;
    llama_token next = token;
    status = append(session, &next, 1);
    if (status != UAIRT_OK) {
      goto done;
    }
  }
  if (pending_len) {
    callback(pending, pending_len, user_data);
  }

done:
  for (size_t i = 0; i < n_loaded; ++i) {
    mtmd_bitmap_free(bitmaps[i]);
  }
  if (chunks) {
    mtmd_input_chunks_free(chunks);
  }
  free(pending);
  if (sampler) {
    llama_sampler_free(sampler);
  }
  if (session_handle) {
    destroy_session(session_handle);
  }
  free(tokens);
  free(media_prompt);
  free(text);
  return status;
}

#define OPTION_NORMALIZE "normalize"
#define OPTION_POOLING "pooling"

typedef struct {
  bool normalize;                       /* true: unit length */
  enum llama_pooling_type pooling;      /* UNSPECIFIED: the model's own */
} embed_options_t;

static const char* pooling_name(enum llama_pooling_type pooling) {
  switch (pooling) {
    case LLAMA_POOLING_TYPE_NONE:
      return "none";
    case LLAMA_POOLING_TYPE_MEAN:
      return "mean";
    case LLAMA_POOLING_TYPE_CLS:
      return "cls";
    case LLAMA_POOLING_TYPE_LAST:
      return "last";
    case LLAMA_POOLING_TYPE_RANK:
      return "rank";
    default:
      return "unspecified";
  }
}

static uairt_status parse_embed_options(const uairt_option* options, size_t num_options, embed_options_t* out) {
  *out = (embed_options_t){.normalize = true, .pooling = LLAMA_POOLING_TYPE_UNSPECIFIED};
  for (size_t i = 0; i < num_options; ++i) {
    const char* key = options[i].key;
    const char* value = options[i].value ? options[i].value : "";
    if (strcmp(key, OPTION_NORMALIZE) == 0) {
      if (strcmp(value, "true") == 0 || strcmp(value, "1") == 0) {
        out->normalize = true;
      } else if (strcmp(value, "false") == 0 || strcmp(value, "0") == 0) {
        out->normalize = false;
      } else {
        fail("invalid value '%s' for option 'normalize'", value);
        return UAIRT_ERR_INVALID_ARGUMENT;
      }
    } else if (strcmp(key, OPTION_POOLING) == 0) {
      if (strcmp(value, "mean") == 0) {
        out->pooling = LLAMA_POOLING_TYPE_MEAN;
      } else if (strcmp(value, "cls") == 0) {
        out->pooling = LLAMA_POOLING_TYPE_CLS;
      } else if (strcmp(value, "last") == 0) {
        out->pooling = LLAMA_POOLING_TYPE_LAST;
      } else {
        fail("invalid value '%s' for option 'pooling' (mean, cls or last)", value);
        return UAIRT_ERR_INVALID_ARGUMENT;
      }
    } else {
      fail("unknown option '%s'", key);
      return UAIRT_ERR_INVALID_ARGUMENT;
    }
  }
  return UAIRT_OK;
}

static uairt_status embed(
    void* handle,
    const char* text,
    const uairt_option* options,
    size_t num_options,
    float* out,
    size_t capacity,
    size_t* out_count) {
  const model_t* model = handle;
  embed_options_t opts;
  uairt_status status = parse_embed_options(options, num_options, &opts);
  if (status != UAIRT_OK) {
    return status;
  }
  size_t text_len = strlen(text);
  int32_t* tokens = NULL;
  struct llama_context* ctx = NULL;
  struct llama_batch batch = {0};
  bool has_batch = false;

  if (text_len > INT32_MAX) {
    fail("text is too large to tokenize");
    status = UAIRT_ERR_INVALID_ARGUMENT;
    goto done;
  }
  int32_t needed = -llama_tokenize(model->vocab, text, (int32_t)text_len, NULL, 0, true, true);
  if (needed <= 0) {
    fail("cannot tokenize the text");
    status = UAIRT_ERR_INVALID_ARGUMENT;
    goto done;
  }
  tokens = malloc((size_t)needed * sizeof(*tokens));
  if (!tokens) {
    status = UAIRT_ERR_OUT_OF_MEMORY;
    goto done;
  }
  if (llama_tokenize(model->vocab, text, (int32_t)text_len, tokens, needed, true, true) != needed) {
    fail("cannot tokenize the text");
    status = UAIRT_ERR_RUNTIME;
    goto done;
  }
  if (model->n_ctx_train > 0 && needed > model->n_ctx_train) {
    fail("the text is %d tokens and the model takes at most %d", needed, model->n_ctx_train);
    status = UAIRT_ERR_INVALID_ARGUMENT;
    goto done;
  }

  int32_t dim = llama_model_n_embd_out(model->model);
  if (dim <= 0) {
    fail("this model has no embedding output");
    status = UAIRT_ERR_UNSUPPORTED;
    goto done;
  }
  *out_count = (size_t)dim;
  if (capacity < (size_t)dim) {
    fail("embedding buffer too small: %zu values needed", (size_t)dim);
    status = UAIRT_ERR_INVALID_ARGUMENT;
    goto done;
  }

  uint32_t n_tokens = (uint32_t)needed;
  struct llama_context_params params = llama_context_default_params();
  params.embeddings = true;
  params.pooling_type = opts.pooling;
  params.n_ctx = n_tokens;
  params.n_batch = n_tokens;
  params.n_ubatch = n_tokens;
  params.no_perf = true;
  ctx = llama_init_from_model(model->model, params);
  if (!ctx) {
    fail("cannot create a llama.cpp context for the embedding (out of memory?)");
    status = UAIRT_ERR_OUT_OF_MEMORY;
    goto done;
  }

  enum llama_pooling_type pooling = llama_pooling_type(ctx);
  if (pooling == LLAMA_POOLING_TYPE_NONE || pooling == LLAMA_POOLING_TYPE_RANK) {
    fail("this model has no pooled embedding (pooling %s); pass pooling=mean, cls or last", pooling_name(pooling));
    status = UAIRT_ERR_UNSUPPORTED;
    goto done;
  }

  batch = llama_batch_init((int32_t)n_tokens, 0, 1);
  has_batch = true;
  batch.n_tokens = (int32_t)n_tokens;
  for (int32_t i = 0; i < (int32_t)n_tokens; ++i) {
    batch.token[i] = tokens[i];
    batch.pos[i] = i;
    batch.n_seq_id[i] = 1;
    batch.seq_id[i][0] = 0;
    batch.logits[i] = 1;
  }

  int result;
  if (llama_model_has_encoder(model->model) && !llama_model_has_decoder(model->model)) {
    result = llama_encode(ctx, batch);
  } else {
    llama_memory_clear(llama_get_memory(ctx), true);
    result = llama_decode(ctx, batch);
  }
  if (result != 0) {
    fail("llama.cpp could not compute the embedding (%d)", result);
    status = UAIRT_ERR_RUNTIME;
    goto done;
  }

  const float* v = llama_get_embeddings_seq(ctx, 0);
  if (!v) {
    fail("llama.cpp returned no embedding");
    status = UAIRT_ERR_RUNTIME;
    goto done;
  }
  if (opts.normalize) {
    double sum = 0.0;
    for (int32_t i = 0; i < dim; ++i) {
      sum += (double)v[i] * (double)v[i];
    }
    sum = sqrt(sum);
    float norm = sum > 0.0 ? (float)(1.0 / sum) : 0.0f;
    for (int32_t i = 0; i < dim; ++i) {
      out[i] = v[i] * norm;
    }
  } else {
    memcpy(out, v, (size_t)dim * sizeof(float));
  }

done:
  if (has_batch) {
    llama_batch_free(batch);
  }
  if (ctx) {
    llama_free(ctx);
  }
  free(tokens);
  return status;
}

static const uairt_embed_api kEmbed = {
    .struct_size = sizeof(uairt_embed_api),
    .abi_version = UAIRT_EMBED_ABI_VERSION,
    .embed = embed,
};

static const uairt_text_api kText = {
    .struct_size = sizeof(uairt_text_api),
    .abi_version = UAIRT_TEXT_ABI_VERSION,
    .complete = complete,
};

static const uairt_session_api kSession = {
    .struct_size = sizeof(uairt_session_api),
    .abi_version = UAIRT_SESSION_ABI_VERSION,
    .vocab_size = vocab_size,
    .tokenize = tokenize,
    .detokenize = detokenize,
    .create_session = create_session,
    .destroy_session = destroy_session,
    .append = append,
    .logits = logits,
    .position = position,
    .reset = reset,
    .is_end_of_generation = is_end_of_generation,
};

static const uairt_backend_api kApi = {
    .struct_size = sizeof(uairt_backend_api),
    .abi_version = UAIRT_BACKEND_ABI_VERSION,
    .name = "llamacpp",
    .supported_domains = UAIRT_MEM_HOST,
    .create_engine = create_engine,
    .destroy_engine = destroy_engine,
    .load_model = load_model,
    .destroy_model = destroy_model,
    .num_inputs = num_io,
    .num_outputs = num_io,
    .input_info = io_info,
    .output_info = io_info,
    .run = run,
    .session = &kSession,
    .text = &kText,
    .embed = &kEmbed,
};

UAIRT_API const uairt_backend_api* UAIRT_BACKEND_ENTRY(const uairt_host_api* host) {
  g_host = host;
  return &kApi;
}
