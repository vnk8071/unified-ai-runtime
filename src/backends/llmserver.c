/* SPDX-License-Identifier: Apache-2.0 */
/*
 * Language model server backend: attaches to a running server or a cloud endpoint (Ollama, LM Studio, SGLang, OpenAI,
 * Groq, OpenRouter, DeepSeek, Mistral, a self-hosted gateway) that speaks the OpenAI chat completions API over HTTP
 * with libcurl. The `provider` option names a cloud API; the `image` and `audio` options send media to multimodal
 * models. It never starts or installs a server. A model is a model name; it has no tensors and no sessions, only the
 * text and embedding APIs (uairt_model_complete, /embeddings via uairt_model_embed).
 */
#include <errno.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <curl/curl.h>
#include <uairt/uairt_backend.h>

#include "common.h"

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <pthread.h>
#endif

#define OPTION_PRESET "preset"
#define OPTION_PROVIDER "provider"
#define OPTION_BASE_URL "base_url"
#define OPTION_API_KEY "api_key"
#define OPTION_API_KEY_ENV "api_key_env"
#define OPTION_CHECK_MODEL "check_model"
#define OPTION_TIMEOUT "timeout_s"
#define OPTION_MAX_TOKENS "max_tokens"
#define OPTION_TEMPERATURE "temperature"
#define OPTION_TOP_P "top_p"
#define OPTION_SEED "seed"
#define OPTION_SYSTEM "system"
#define OPTION_IMAGE "image"
#define OPTION_AUDIO "audio"
#define OPTION_NORMALIZE "normalize"
#define OPTION_DIMENSIONS "dimensions"
#define OPTION_POOLING "pooling"

#define URL_MAX 256
#define KEY_MAX 256
#define NAME_MAX_LEN 256
#define DEFAULT_TIMEOUT_S 120
#define CONNECT_TIMEOUT_S 5
#define MODELS_BODY_MAX (4u << 20)
#define LINE_MAX_BYTES (8u << 20)
#define ERROR_BODY_MAX (64u << 10)
#define JSON_MAX_DEPTH 64
#define MEDIA_MAX 16
#define MEDIA_FILE_MAX (20u << 20)
#define EMBEDDING_MAX 65536

static const uairt_host_api* g_host;

#define fail(...) uairt_backend_fail(g_host, __VA_ARGS__)

typedef struct {
  const char* name;
  const char* base_url;
} preset_t;

static const preset_t kPresets[] = {
    {"ollama", "http://127.0.0.1:11434"},
    {"lmstudio", "http://127.0.0.1:1234"},
    {"sglang", "http://127.0.0.1:30000"},
};

typedef struct {
  const char* name;
  const char* api_root;
  const char* key_env;
  bool check_model;
} provider_t;

static const provider_t kProviders[] = {
    {"openai", "https://api.openai.com/v1", "OPENAI_API_KEY", true},
    {"groq", "https://api.groq.com/openai/v1", "GROQ_API_KEY", true},
    {"openrouter", "https://openrouter.ai/api/v1", "OPENROUTER_API_KEY", true},
    {"deepseek", "https://api.deepseek.com/v1", "DEEPSEEK_API_KEY", true},
    {"mistral", "https://api.mistral.ai/v1", "MISTRAL_API_KEY", true},
    {"anthropic", "https://api.anthropic.com/v1", "ANTHROPIC_API_KEY", false},
    {"gemini", "https://generativelanguage.googleapis.com/v1beta/openai", "GEMINI_API_KEY", true},
};

typedef struct {
  char preset[16];
  char api_root[URL_MAX];
  char api_key[KEY_MAX];
  long timeout_s;
  bool check_model;
} engine_t;

typedef struct {
  const engine_t* engine;
  char name[NAME_MAX_LEN];
} model_t;

/* ---- growable buffer ---- */

typedef struct {
  char* data;
  size_t len;
  size_t cap;
} buf_t;

static bool buf_append(buf_t* b, const char* data, size_t n) {
  if (n >= SIZE_MAX - b->len - 1) {
    return false;
  }
  if (b->len + n + 1 > b->cap) {
    size_t cap = b->cap ? b->cap : 256;
    while (cap < b->len + n + 1) {
      if (cap > SIZE_MAX / 2) {
        return false;
      }
      cap *= 2;
    }
    char* grown = realloc(b->data, cap);
    if (!grown) {
      return false;
    }
    b->data = grown;
    b->cap = cap;
  }
  memcpy(b->data + b->len, data, n);
  b->len += n;
  b->data[b->len] = '\0';
  return true;
}

static bool buf_puts(buf_t* b, const char* text) {
  return buf_append(b, text, strlen(text));
}

static void buf_free(buf_t* b) {
  free(b->data);
  memset(b, 0, sizeof(*b));
}

/* ---- JSON: just enough to read the fields of the replies ---- */

typedef struct {
  const char* p;
  const char* end;
} cursor_t;

static void skip_ws(cursor_t* c) {
  while (c->p < c->end && (*c->p == ' ' || *c->p == '\t' || *c->p == '\n' || *c->p == '\r')) {
    ++c->p;
  }
}

static int hex4(const char* p) {
  int value = 0;
  for (int i = 0; i < 4; ++i) {
    char ch = p[i];
    value <<= 4;
    if (ch >= '0' && ch <= '9') {
      value |= ch - '0';
    } else if (ch >= 'a' && ch <= 'f') {
      value |= ch - 'a' + 10;
    } else if (ch >= 'A' && ch <= 'F') {
      value |= ch - 'A' + 10;
    } else {
      return -1;
    }
  }
  return value;
}

static bool put_utf8(buf_t* out, unsigned long cp) {
  char bytes[4];
  size_t n;
  if (cp < 0x80) {
    bytes[0] = (char)cp;
    n = 1;
  } else if (cp < 0x800) {
    bytes[0] = (char)(0xC0 | (cp >> 6));
    bytes[1] = (char)(0x80 | (cp & 0x3F));
    n = 2;
  } else if (cp < 0x10000) {
    bytes[0] = (char)(0xE0 | (cp >> 12));
    bytes[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
    bytes[2] = (char)(0x80 | (cp & 0x3F));
    n = 3;
  } else {
    bytes[0] = (char)(0xF0 | (cp >> 18));
    bytes[1] = (char)(0x80 | ((cp >> 12) & 0x3F));
    bytes[2] = (char)(0x80 | ((cp >> 6) & 0x3F));
    bytes[3] = (char)(0x80 | (cp & 0x3F));
    n = 4;
  }
  return buf_append(out, bytes, n);
}

/* `c` is at the opening quote. Appends the unescaped text to `out` (NULL: skip). Leaves `c` after the closing quote. */
static bool parse_string(cursor_t* c, buf_t* out) {
  if (c->p >= c->end || *c->p != '"') {
    return false;
  }
  ++c->p;
  while (c->p < c->end) {
    unsigned char ch = (unsigned char)*c->p++;
    if (ch == '"') {
      return true;
    }
    if (ch < 0x20) {
      return false;
    }
    if (ch != '\\') {
      if (out && !buf_append(out, (const char*)&ch, 1)) {
        return false;
      }
      continue;
    }
    if (c->p >= c->end) {
      return false;
    }
    char esc = *c->p++;
    char plain = 0;
    switch (esc) {
      case '"': plain = '"'; break;
      case '\\': plain = '\\'; break;
      case '/': plain = '/'; break;
      case 'b': plain = '\b'; break;
      case 'f': plain = '\f'; break;
      case 'n': plain = '\n'; break;
      case 'r': plain = '\r'; break;
      case 't': plain = '\t'; break;
      case 'u': {
        if (c->end - c->p < 4) {
          return false;
        }
        int hi = hex4(c->p);
        if (hi < 0) {
          return false;
        }
        c->p += 4;
        unsigned long cp = (unsigned long)hi;
        if (hi >= 0xD800 && hi <= 0xDBFF) {
          if (c->end - c->p < 6 || c->p[0] != '\\' || c->p[1] != 'u') {
            return false;
          }
          int lo = hex4(c->p + 2);
          if (lo < 0xDC00 || lo > 0xDFFF) {
            return false;
          }
          c->p += 6;
          cp = 0x10000 + (((unsigned long)hi - 0xD800) << 10) + ((unsigned long)lo - 0xDC00);
        } else if (hi >= 0xDC00 && hi <= 0xDFFF) {
          return false;
        }
        if (out && !put_utf8(out, cp)) {
          return false;
        }
        continue;
      }
      default:
        return false;
    }
    if (out && !buf_append(out, &plain, 1)) {
      return false;
    }
  }
  return false;
}

static bool skip_value(cursor_t* c, int depth) {
  if (depth > JSON_MAX_DEPTH) {
    return false;
  }
  skip_ws(c);
  if (c->p >= c->end) {
    return false;
  }
  if (*c->p == '"') {
    return parse_string(c, NULL);
  }
  if (*c->p == '{' || *c->p == '[') {
    char close = *c->p == '{' ? '}' : ']';
    bool is_object = close == '}';
    ++c->p;
    skip_ws(c);
    if (c->p < c->end && *c->p == close) {
      ++c->p;
      return true;
    }
    for (;;) {
      skip_ws(c);
      if (is_object) {
        if (!parse_string(c, NULL)) {
          return false;
        }
        skip_ws(c);
        if (c->p >= c->end || *c->p != ':') {
          return false;
        }
        ++c->p;
      }
      if (!skip_value(c, depth + 1)) {
        return false;
      }
      skip_ws(c);
      if (c->p >= c->end) {
        return false;
      }
      if (*c->p == ',') {
        ++c->p;
        continue;
      }
      if (*c->p == close) {
        ++c->p;
        return true;
      }
      return false;
    }
  }
  const char* start = c->p;
  while (c->p < c->end && !strchr(",]} \t\r\n", *c->p)) {
    ++c->p;
  }
  return c->p > start;
}

/* `c` is at an object. On success `*out` is at the value of `key`. */
static bool obj_find(cursor_t c, const char* key, cursor_t* out) {
  skip_ws(&c);
  if (c.p >= c.end || *c.p != '{') {
    return false;
  }
  ++c.p;
  skip_ws(&c);
  if (c.p < c.end && *c.p == '}') {
    return false;
  }
  for (;;) {
    skip_ws(&c);
    buf_t name = {0};
    bool ok = parse_string(&c, &name);
    bool match = ok && name.data && strcmp(name.data, key) == 0;
    buf_free(&name);
    if (!ok) {
      return false;
    }
    skip_ws(&c);
    if (c.p >= c.end || *c.p != ':') {
      return false;
    }
    ++c.p;
    skip_ws(&c);
    if (match) {
      *out = c;
      return true;
    }
    if (!skip_value(&c, 1)) {
      return false;
    }
    skip_ws(&c);
    if (c.p < c.end && *c.p == ',') {
      ++c.p;
      continue;
    }
    return false;
  }
}

/* `c` is at an array. On success `*out` is at element `index`. */
static bool arr_at(cursor_t c, size_t index, cursor_t* out) {
  skip_ws(&c);
  if (c.p >= c.end || *c.p != '[') {
    return false;
  }
  ++c.p;
  skip_ws(&c);
  if (c.p < c.end && *c.p == ']') {
    return false;
  }
  for (size_t i = 0;; ++i) {
    skip_ws(&c);
    if (i == index) {
      *out = c;
      return true;
    }
    if (!skip_value(&c, 1)) {
      return false;
    }
    skip_ws(&c);
    if (c.p < c.end && *c.p == ',') {
      ++c.p;
      continue;
    }
    return false;
  }
}

static bool value_is(cursor_t v, char first) {
  skip_ws(&v);
  return v.p < v.end && *v.p == first;
}

/* The text of an error reply: "error" as a string or as an object with "message", or a top-level "message". */
static void error_text(const char* json, size_t len, buf_t* out) {
  cursor_t root = {json, json + len};
  cursor_t first;
  if (arr_at(root, 0, &first)) {
    root = first; /* some providers wrap the error object in a single-element array */
  }
  cursor_t v;
  if (obj_find(root, "error", &v)) {
    if (value_is(v, '"')) {
      skip_ws(&v);
      parse_string(&v, out);
      return;
    }
    cursor_t m;
    if (value_is(v, '{') && obj_find(v, "message", &m) && value_is(m, '"')) {
      skip_ws(&m);
      parse_string(&m, out);
      return;
    }
  }
  if (obj_find(root, "message", &v) && value_is(v, '"')) {
    skip_ws(&v);
    parse_string(&v, out);
  }
}

/* ---- HTTP ---- */

#if defined(_WIN32)
static INIT_ONCE g_once = INIT_ONCE_STATIC_INIT;
static BOOL CALLBACK init_curl_once(PINIT_ONCE once, PVOID param, PVOID* context) {
  (void)once;
  (void)param;
  (void)context;
  curl_global_init(CURL_GLOBAL_DEFAULT);
  return TRUE;
}
static void ensure_curl(void) {
  InitOnceExecuteOnce(&g_once, init_curl_once, NULL, NULL);
}
#else
static pthread_once_t g_once = PTHREAD_ONCE_INIT;
static void init_curl(void) {
  curl_global_init(CURL_GLOBAL_DEFAULT);
}
static void ensure_curl(void) {
  pthread_once(&g_once, init_curl);
}
#endif

typedef struct {
  CURL* curl;
  long http_code;
  buf_t body;      /* whole reply (GET), or the error body of a failed POST */
  size_t body_max;
  bool stream;     /* POST: parse server-sent events */
  buf_t line;
  uairt_text_callback callback;
  void* user_data;
  bool stopped;    /* the caller's callback asked to stop */
  bool done;       /* the stream ended with [DONE]; the rest of the reply is ignored */
  bool oom;
  bool overflow;
  buf_t stream_error;
} request_t;

/* Handles one "data:" payload of the event stream. Returns false to stop reading. */
static bool handle_event(request_t* r, const char* json, size_t len) {
  if (len == 6 && memcmp(json, "[DONE]", 6) == 0) {
    r->done = true;
    return false;
  }
  cursor_t root = {json, json + len};
  cursor_t choices, first, delta, content;
  if (obj_find(root, "choices", &choices) && arr_at(choices, 0, &first) && obj_find(first, "delta", &delta) &&
      obj_find(delta, "content", &content) && value_is(content, '"')) {
    buf_t text = {0};
    skip_ws(&content);
    bool ok = parse_string(&content, &text);
    if (ok && text.len) {
      if (r->callback(text.data, text.len, r->user_data) != 0) {
        r->stopped = true;
        buf_free(&text);
        return false;
      }
    } else if (!ok && !text.data) {
      r->oom = true;
    }
    buf_free(&text);
    return true;
  }
  if (!r->stream_error.len) {
    error_text(json, len, &r->stream_error);
  }
  return true;
}

static void consume_lines(request_t* r, bool* more) {
  size_t start = 0;
  while (*more) {
    char* nl = memchr(r->line.data + start, '\n', r->line.len - start);
    if (!nl) {
      break;
    }
    size_t end = (size_t)(nl - r->line.data);
    size_t line_len = end - start;
    const char* line = r->line.data + start;
    if (line_len && line[line_len - 1] == '\r') {
      --line_len;
    }
    if (line_len >= 5 && memcmp(line, "data:", 5) == 0) {
      line += 5;
      line_len -= 5;
      if (line_len && *line == ' ') {
        ++line;
        --line_len;
      }
      *more = handle_event(r, line, line_len);
    }
    start = end + 1;
  }
  memmove(r->line.data, r->line.data + start, r->line.len - start);
  r->line.len -= start;
  r->line.data[r->line.len] = '\0';
}

static size_t on_write(char* ptr, size_t size, size_t nmemb, void* userdata) {
  request_t* r = userdata;
  size_t n = size * nmemb;
  curl_easy_getinfo(r->curl, CURLINFO_RESPONSE_CODE, &r->http_code);
  if (!r->stream || r->http_code >= 400) {
    if (r->body.len + n > r->body_max) {
      r->overflow = true;
      return 0;
    }
    if (!buf_append(&r->body, ptr, n)) {
      r->oom = true;
      return 0;
    }
    return n;
  }
  if (r->done) {
    return n;
  }
  if (r->line.len + n > LINE_MAX_BYTES) {
    r->overflow = true;
    return 0;
  }
  if (!buf_append(&r->line, ptr, n)) {
    r->oom = true;
    return 0;
  }
  bool more = true;
  consume_lines(r, &more);
  (void)more;
  return r->stopped || r->oom ? 0 : n;
}

static uairt_status http_error_status(long code) {
  if (code == 404) {
    return UAIRT_ERR_NOT_FOUND;
  }
  if (code == 408 || code == 429 || code >= 500) {
    return UAIRT_ERR_RUNTIME;
  }
  return UAIRT_ERR_INVALID_ARGUMENT;
}

/*
 * GET (body NULL) or POST `body` as JSON to `path`. The reply is read into `r`. A transport failure, an HTTP error
 * status or an unreadable reply returns a status with the error already set.
 */
static uairt_status perform(const engine_t* engine, const char* path, const char* body, request_t* r) {
  char url[URL_MAX + 64];
  snprintf(url, sizeof(url), "%s%s", engine->api_root, path);
  char errbuf[CURL_ERROR_SIZE] = "";
  CURL* curl = curl_easy_init();
  if (!curl) {
    fail("cannot initialize libcurl");
    return UAIRT_ERR_RUNTIME;
  }
  r->curl = curl;
  struct curl_slist* headers = NULL;
  if (body) {
    headers = curl_slist_append(headers, "Content-Type: application/json");
    headers = curl_slist_append(headers, r->stream ? "Accept: text/event-stream" : "Accept: application/json");
  }
  if (engine->api_key[0]) {
    char auth[KEY_MAX + 32];
    snprintf(auth, sizeof(auth), "Authorization: Bearer %s", engine->api_key);
    headers = curl_slist_append(headers, auth);
  }
  curl_easy_setopt(curl, CURLOPT_URL, url);
  curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);
  curl_easy_setopt(curl, CURLOPT_ERRORBUFFER, errbuf);
  curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, (long)CONNECT_TIMEOUT_S);
  curl_easy_setopt(curl, CURLOPT_NOSIGNAL, 1L);
#if LIBCURL_VERSION_NUM >= 0x075500
  curl_easy_setopt(curl, CURLOPT_PROTOCOLS_STR, "http,https");
#else
  curl_easy_setopt(curl, CURLOPT_PROTOCOLS, (long)(CURLPROTO_HTTP | CURLPROTO_HTTPS));
#endif
  curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 0L);
  if (body) {
    curl_easy_setopt(curl, CURLOPT_LOW_SPEED_LIMIT, 1L);
    curl_easy_setopt(curl, CURLOPT_LOW_SPEED_TIME, engine->timeout_s);
    curl_easy_setopt(curl, CURLOPT_POST, 1L);
    curl_easy_setopt(curl, CURLOPT_POSTFIELDS, body);
  } else {
    curl_easy_setopt(curl, CURLOPT_TIMEOUT, engine->timeout_s);
  }
  curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, on_write);
  curl_easy_setopt(curl, CURLOPT_WRITEDATA, r);

  CURLcode rc = curl_easy_perform(curl);
  curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &r->http_code);
  curl_slist_free_all(headers);
  curl_easy_cleanup(curl);
  r->curl = NULL;

  if (r->oom) {
    return UAIRT_ERR_OUT_OF_MEMORY;
  }
  if (r->stopped && rc == CURLE_WRITE_ERROR) {
    return UAIRT_OK;
  }
  if (r->http_code >= 400) {
    buf_t text = {0};
    if (r->body.len) {
      error_text(r->body.data, r->body.len, &text);
    }
    fail("%s answered HTTP %ld%s%s", engine->api_root, r->http_code, text.len ? ": " : "", text.len ? text.data : "");
    buf_free(&text);
    return http_error_status(r->http_code);
  }
  if (r->overflow) {
    fail("reply from %s is larger than the backend accepts", engine->api_root);
    return UAIRT_ERR_RUNTIME;
  }
  if (rc != CURLE_OK) {
    fail("cannot reach %s: %s", engine->api_root, errbuf[0] ? errbuf : curl_easy_strerror(rc));
    return UAIRT_ERR_IO;
  }
  return UAIRT_OK;
}

static void request_free(request_t* r) {
  buf_free(&r->body);
  buf_free(&r->line);
  buf_free(&r->stream_error);
}

/* ---- options ---- */

/* The JSON number grammar, so that a user value can be copied into the request without being reformatted. */
static bool is_json_number(const char* s) {
  const char* p = s;
  if (*p == '-') {
    ++p;
  }
  if (*p == '0') {
    ++p;
  } else if (*p >= '1' && *p <= '9') {
    while (*p >= '0' && *p <= '9') {
      ++p;
    }
  } else {
    return false;
  }
  if (*p == '.') {
    ++p;
    if (*p < '0' || *p > '9') {
      return false;
    }
    while (*p >= '0' && *p <= '9') {
      ++p;
    }
  }
  if (*p == 'e' || *p == 'E') {
    ++p;
    if (*p == '+' || *p == '-') {
      ++p;
    }
    if (*p < '0' || *p > '9') {
      return false;
    }
    while (*p >= '0' && *p <= '9') {
      ++p;
    }
  }
  return *p == '\0';
}

static bool parse_long(const char* text, long min, long max, long* out) {
  char* end = NULL;
  errno = 0;
  long value = strtol(text, &end, 10);
  if (end == text || *end || errno || value < min || value > max) {
    return false;
  }
  *out = value;
  return true;
}

static bool parse_real(const char* text, double min, double max, bool min_open, const char** out) {
  if (!is_json_number(text)) {
    return false;
  }
  double value = strtod(text, NULL);
  if (!isfinite(value) || value > max || value < min || (min_open && value == min)) {
    return false;
  }
  *out = text;
  return true;
}

/* Reads a JSON number at `c`, leaving `c` after the token. Rejects tokens of 64 bytes or more and non-finite values. */
static bool parse_number(cursor_t* c, double* out) {
  skip_ws(c);
  const char* start = c->p;
  while (c->p < c->end && !strchr(",]} \t\r\n", *c->p)) {
    ++c->p;
  }
  size_t n = (size_t)(c->p - start);
  if (n == 0 || n >= 64) {
    return false;
  }
  char text[64];
  memcpy(text, start, n);
  text[n] = '\0';
  if (!is_json_number(text)) {
    return false;
  }
  double value = strtod(text, NULL);
  if (!isfinite(value) || fabs(value) > FLT_MAX) {
    return false;
  }
  *out = value;
  return true;
}

/* ASCII case-insensitive compare of exactly `n` bytes (strncasecmp is not portable to MSVC). */
static bool ascii_ieq(const char* a, const char* b, size_t n) {
  for (size_t i = 0; i < n; ++i) {
    char ca = a[i];
    char cb = b[i];
    if (ca >= 'A' && ca <= 'Z') {
      ca = (char)(ca - 'A' + 'a');
    }
    if (cb >= 'A' && cb <= 'Z') {
      cb = (char)(cb - 'A' + 'a');
    }
    if (ca != cb) {
      return false;
    }
  }
  return true;
}

/* True if `host` is a dotted quad in 127/8: exactly four parts, each 1-3 digits and <= 255, the first 127. */
static bool is_loopback_quad(const char* host, size_t len) {
  int first = -1;
  int value = 0;
  int digits = 0;
  int parts = 0;
  for (size_t i = 0; i < len; ++i) {
    char ch = host[i];
    if (ch >= '0' && ch <= '9') {
      if (digits == 3) {
        return false;
      }
      value = value * 10 + (ch - '0');
      ++digits;
    } else if (ch == '.') {
      if (digits == 0 || value > 255) {
        return false;
      }
      if (parts == 0) {
        first = value;
      }
      ++parts;
      if (parts > 3) {
        return false;
      }
      value = 0;
      digits = 0;
    } else {
      return false;
    }
  }
  if (digits == 0 || value > 255) {
    return false;
  }
  if (parts == 0) {
    first = value;
  }
  return parts + 1 == 4 && first == 127;
}

/* `url_after_scheme` starts at the text after "://". True if the host in its authority is loopback. */
static bool is_loopback_host(const char* url_after_scheme) {
  const char* slash = strchr(url_after_scheme, '/');
  size_t len = slash ? (size_t)(slash - url_after_scheme) : strlen(url_after_scheme);
  const char* host;
  const char* host_end;
  if (len && url_after_scheme[0] == '[') {
    const char* close = memchr(url_after_scheme, ']', len);
    if (!close) {
      return false;
    }
    host = url_after_scheme + 1;
    host_end = close;
    const char* p = close + 1;
    if (p < url_after_scheme + len) {
      if (*p != ':') {
        return false;
      }
      ++p;
      if (p == url_after_scheme + len) {
        return false;
      }
      for (; p < url_after_scheme + len; ++p) {
        if (*p < '0' || *p > '9') {
          return false;
        }
      }
    }
    return host_end - host == 3 && host[0] == ':' && host[1] == ':' && host[2] == '1';
  }
  const char* colon = memchr(url_after_scheme, ':', len);
  host = url_after_scheme;
  host_end = colon ? colon : url_after_scheme + len;
  if (colon) {
    const char* p = colon + 1;
    if (p == url_after_scheme + len) {
      return false;
    }
    for (; p < url_after_scheme + len; ++p) {
      if (*p < '0' || *p > '9') {
        return false;
      }
    }
  }
  size_t host_len = (size_t)(host_end - host);
  if (host_len == 0) {
    return false;
  }
  if (host_len == 9 && ascii_ieq(host, "localhost", 9)) {
    return true;
  }
  return is_loopback_quad(host, host_len);
}

static uairt_status create_engine(const uairt_option* options, size_t num_options, void** out_engine) {
  engine_t* engine = calloc(1, sizeof(*engine));
  if (!engine) {
    return UAIRT_ERR_OUT_OF_MEMORY;
  }
  engine->timeout_s = DEFAULT_TIMEOUT_S;
  engine->check_model = true;
  const char* preset_url = NULL;
  const provider_t* provider = NULL;
  bool has_api_key = false;
  bool has_api_key_env = false;
  bool has_check_model = false;
  for (size_t i = 0; i < num_options; ++i) {
    const char* key = options[i].key;
    const char* value = options[i].value ? options[i].value : "";
    if (strcmp(key, OPTION_PRESET) == 0) {
      for (size_t p = 0; p < sizeof(kPresets) / sizeof(kPresets[0]); ++p) {
        if (strcmp(value, kPresets[p].name) == 0) {
          snprintf(engine->preset, sizeof(engine->preset), "%s", kPresets[p].name);
          preset_url = kPresets[p].base_url;
        }
      }
      if (!preset_url) {
        fail("%s must be ollama, lmstudio or sglang, got '%s'", OPTION_PRESET, value);
        free(engine);
        return UAIRT_ERR_INVALID_ARGUMENT;
      }
    } else if (strcmp(key, OPTION_PROVIDER) == 0) {
      for (size_t p = 0; p < sizeof(kProviders) / sizeof(kProviders[0]); ++p) {
        if (strcmp(value, kProviders[p].name) == 0) {
          provider = &kProviders[p];
        }
      }
      if (!provider) {
        fail("%s must be one of openai, groq, openrouter, deepseek, mistral, anthropic or gemini, got '%s'",
             OPTION_PROVIDER, value);
        free(engine);
        return UAIRT_ERR_INVALID_ARGUMENT;
      }
    } else if (strcmp(key, OPTION_BASE_URL) == 0) {
      size_t n = strlen(value);
      while (n && value[n - 1] == '/') {
        --n;
      }
      if (strchr(value, '@')) {
        fail("base_url must not contain credentials; use api_key or api_key_env");
        free(engine);
        return UAIRT_ERR_INVALID_ARGUMENT;
      }
      bool http = strncmp(value, "http://", 7) == 0 || strncmp(value, "https://", 8) == 0;
      size_t scheme_len = http ? (value[4] == 's' ? 8u : 7u) : 0u;
      if (http && n >= 3 && value[n - 1] == '1' && value[n - 2] == 'v' && value[n - 3] == '/' &&
          n - 3 > scheme_len) {
        n -= 3;
        while (n && value[n - 1] == '/') {
          --n;
        }
      }
      if (!http || n + 3 >= sizeof(engine->api_root) || n <= scheme_len || (http && value[scheme_len] == '/')) {
        fail("%s must be an http:// or https:// URL of at most %d characters, got '%s'", OPTION_BASE_URL, URL_MAX - 4,
             value);
        free(engine);
        return UAIRT_ERR_INVALID_ARGUMENT;
      }
      memcpy(engine->api_root, value, n);
      memcpy(engine->api_root + n, "/v1", 3);
      engine->api_root[n + 3] = '\0';
    } else if (strcmp(key, OPTION_API_KEY) == 0) {
      has_api_key = true;
      if (strlen(value) >= sizeof(engine->api_key) || strpbrk(value, "\r\n")) {
        fail("%s must be a single line of at most %d characters", OPTION_API_KEY, KEY_MAX - 1);
        free(engine);
        return UAIRT_ERR_INVALID_ARGUMENT;
      }
      snprintf(engine->api_key, sizeof(engine->api_key), "%s", value);
    } else if (strcmp(key, OPTION_API_KEY_ENV) == 0) {
      has_api_key_env = true;
      size_t name_len = strlen(value);
      bool valid_name = name_len >= 1 && name_len <= 127;
      if (valid_name) {
        char first = value[0];
        valid_name = (first >= 'A' && first <= 'Z') || (first >= 'a' && first <= 'z') || first == '_';
        for (size_t k = 1; valid_name && k < name_len; ++k) {
          char ch = value[k];
          valid_name = (ch >= 'A' && ch <= 'Z') || (ch >= 'a' && ch <= 'z') || (ch >= '0' && ch <= '9') || ch == '_';
        }
      }
      if (!valid_name) {
        fail("%s must be an environment variable name, got '%s'", OPTION_API_KEY_ENV, value);
        free(engine);
        return UAIRT_ERR_INVALID_ARGUMENT;
      }
      const char* env_value = getenv(value);
      if (!env_value || !env_value[0]) {
        fail("environment variable %s is not set or empty", value);
        free(engine);
        return UAIRT_ERR_INVALID_ARGUMENT;
      }
      if (strlen(env_value) >= sizeof(engine->api_key) || strpbrk(env_value, "\r\n")) {
        fail("the value of %s must be a single line of at most %d characters", value, KEY_MAX - 1);
        free(engine);
        return UAIRT_ERR_INVALID_ARGUMENT;
      }
      snprintf(engine->api_key, sizeof(engine->api_key), "%s", env_value);
    } else if (strcmp(key, OPTION_CHECK_MODEL) == 0) {
      has_check_model = true;
      if (strcmp(value, "0") == 0) {
        engine->check_model = false;
      } else if (strcmp(value, "1") == 0) {
        engine->check_model = true;
      } else {
        fail("%s must be 0 or 1, got '%s'", OPTION_CHECK_MODEL, value);
        free(engine);
        return UAIRT_ERR_INVALID_ARGUMENT;
      }
    } else if (strcmp(key, OPTION_TIMEOUT) == 0) {
      if (!parse_long(value, 1, 86400, &engine->timeout_s)) {
        fail("%s must be an integer from 1 to 86400, got '%s'", OPTION_TIMEOUT, value);
        free(engine);
        return UAIRT_ERR_INVALID_ARGUMENT;
      }
    } else {
      fail("unknown option '%s'", key);
      free(engine);
      return UAIRT_ERR_INVALID_ARGUMENT;
    }
  }
  if (provider && preset_url) {
    fail("set %s (a local server) or %s (a cloud API), not both", OPTION_PRESET, OPTION_PROVIDER);
    free(engine);
    return UAIRT_ERR_INVALID_ARGUMENT;
  }
  if (has_api_key && has_api_key_env) {
    fail("set %s or %s, not both", OPTION_API_KEY, OPTION_API_KEY_ENV);
    free(engine);
    return UAIRT_ERR_INVALID_ARGUMENT;
  }
  if (provider && !has_api_key && !has_api_key_env) {
    const char* env_value = getenv(provider->key_env);
    if (!env_value || !env_value[0]) {
      fail("provider %s needs an API key: set %s or the api_key / api_key_env option", provider->name,
           provider->key_env);
      free(engine);
      return UAIRT_ERR_INVALID_ARGUMENT;
    }
    if (strlen(env_value) >= sizeof(engine->api_key) || strpbrk(env_value, "\r\n")) {
      fail("the value of %s must be a single line of at most %d characters", provider->key_env, KEY_MAX - 1);
      free(engine);
      return UAIRT_ERR_INVALID_ARGUMENT;
    }
    snprintf(engine->api_key, sizeof(engine->api_key), "%s", env_value);
  }
  if (!has_check_model && provider) {
    engine->check_model = provider->check_model;
  }
  if (!engine->api_root[0]) {
    if (provider) {
      snprintf(engine->api_root, sizeof(engine->api_root), "%s", provider->api_root);
    } else if (preset_url) {
      snprintf(engine->api_root, sizeof(engine->api_root), "%s/v1", preset_url);
    } else {
      fail("set the engine option %s (ollama, lmstudio or sglang), %s (a cloud API) or %s", OPTION_PRESET, OPTION_PROVIDER,
           OPTION_BASE_URL);
      free(engine);
      return UAIRT_ERR_INVALID_ARGUMENT;
    }
  }
  size_t scheme_len = engine->api_root[4] == 's' ? 8u : 7u;
  const char* authority = engine->api_root + scheme_len;
  const char* slash = strchr(authority, '/');
  size_t authority_len = slash ? (size_t)(slash - authority) : strlen(authority);
  if (memchr(authority, '@', authority_len)) {
    fail("base_url must not contain credentials; use api_key or api_key_env");
    free(engine);
    return UAIRT_ERR_INVALID_ARGUMENT;
  }
  if (engine->api_key[0] && engine->api_root[4] != 's' && !is_loopback_host(authority)) {
    fail("refusing to send an API key over http:// to a non-loopback host; use https://");
    free(engine);
    return UAIRT_ERR_INVALID_ARGUMENT;
  }
  ensure_curl();
  *out_engine = engine;
  return UAIRT_OK;
}

static void destroy_engine(void* engine) {
  free(engine);
}

/* ---- model ---- */

/* Ollama lists "llama3.2:latest" and also accepts "llama3.2". */
static bool is_latest_of(const char* listed, const char* name) {
  size_t n = strlen(name);
  return strncmp(listed, name, n) == 0 && strcmp(listed + n, ":latest") == 0;
}

/* Google lists "models/gemini-2.5-flash" and accepts "gemini-2.5-flash". */
static bool is_models_prefixed(const char* listed, const char* name) {
  return strncmp(listed, "models/", 7) == 0 && strcmp(listed + 7, name) == 0;
}

static uairt_status load_model(void* engine_handle, const uairt_model_source* source, void** out_model) {
  const engine_t* engine = engine_handle;
  if (!source->path) {
    fail("llmserver takes a model name in `path`, not a buffer");
    return UAIRT_ERR_UNSUPPORTED;
  }
  if (!source->path[0] || strlen(source->path) >= NAME_MAX_LEN) {
    fail("the model name must be 1 to %d characters", NAME_MAX_LEN - 1);
    return UAIRT_ERR_INVALID_ARGUMENT;
  }

  if (!engine->check_model) {
    model_t* model = calloc(1, sizeof(*model));
    if (!model) {
      return UAIRT_ERR_OUT_OF_MEMORY;
    }
    model->engine = engine;
    snprintf(model->name, sizeof(model->name), "%s", source->path);
    *out_model = model;
    return UAIRT_OK;
  }

  request_t r = {.body_max = MODELS_BODY_MAX};
  uairt_status status = perform(engine, "/models", NULL, &r);
  if (status != UAIRT_OK) {
    request_free(&r);
    return status;
  }
  /* SGLang serves one model and accepts the name "default" for it. */
  bool listed = strcmp(engine->preset, "sglang") == 0 && strcmp(source->path, "default") == 0;
  cursor_t root = {r.body.data ? r.body.data : "", r.body.data ? r.body.data + r.body.len : ""};
  cursor_t data, item, id;
  bool parsed = obj_find(root, "data", &data) && value_is(data, '[');
  for (size_t i = 0; parsed && !listed && arr_at(data, i, &item); ++i) {
    buf_t name = {0};
    if (obj_find(item, "id", &id) && value_is(id, '"')) {
      skip_ws(&id);
      parse_string(&id, &name);
    }
    listed = name.data && (strcmp(name.data, source->path) == 0 || is_latest_of(name.data, source->path) ||
                           is_models_prefixed(name.data, source->path));
    buf_free(&name);
  }
  request_free(&r);
  if (!parsed && !listed) {
    fail("%s/models did not return a model list; is it an OpenAI-compatible server?", engine->api_root);
    return UAIRT_ERR_INCOMPATIBLE_MODEL;
  }
  if (!listed) {
    fail("the server at %s does not list a model named '%s'", engine->api_root, source->path);
    return UAIRT_ERR_NOT_FOUND;
  }

  model_t* model = calloc(1, sizeof(*model));
  if (!model) {
    return UAIRT_ERR_OUT_OF_MEMORY;
  }
  model->engine = engine;
  snprintf(model->name, sizeof(model->name), "%s", source->path);
  *out_model = model;
  return UAIRT_OK;
}

static void destroy_model(void* model) {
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
  fail("llmserver models have no tensors; use uairt_model_complete");
  return UAIRT_ERR_INVALID_ARGUMENT;
}

static uairt_status run(void* model, const uairt_tensor* in, size_t n_in, uairt_tensor* out, size_t n_out) {
  (void)model;
  (void)in;
  (void)n_in;
  (void)out;
  (void)n_out;
  fail("llmserver models run through uairt_model_complete, not uairt_model_run");
  return UAIRT_ERR_UNSUPPORTED;
}

/* Appends `text` as a JSON string literal. */
static bool json_string(buf_t* out, const char* text) {
  if (!buf_puts(out, "\"")) {
    return false;
  }
  for (const char* p = text; *p; ++p) {
    unsigned char ch = (unsigned char)*p;
    char escaped[8];
    switch (ch) {
      case '"': strcpy(escaped, "\\\""); break;
      case '\\': strcpy(escaped, "\\\\"); break;
      case '\n': strcpy(escaped, "\\n"); break;
      case '\r': strcpy(escaped, "\\r"); break;
      case '\t': strcpy(escaped, "\\t"); break;
      default:
        if (ch < 0x20) {
          snprintf(escaped, sizeof(escaped), "\\u%04x", ch);
        } else {
          escaped[0] = (char)ch;
          escaped[1] = '\0';
        }
    }
    if (!buf_puts(out, escaped)) {
      return false;
    }
  }
  return buf_puts(out, "\"");
}

/* Reads `path` fully into `out` (capped at MEDIA_FILE_MAX), setting the error on failure. */
static uairt_status read_file(const char* path, buf_t* out) {
  FILE* file = fopen(path, "rb");
  if (!file) {
    fail("cannot open '%s'", path);
    return UAIRT_ERR_NOT_FOUND;
  }
  char chunk[8192];
  size_t total = 0;
  for (;;) {
    size_t n = fread(chunk, 1, sizeof(chunk), file);
    if (n == 0) {
      if (ferror(file)) {
        fail("cannot read '%s'", path);
        fclose(file);
        return UAIRT_ERR_IO;
      }
      break;
    }
    if (total + n > MEDIA_FILE_MAX) {
      fclose(file);
      fail("'%s' is larger than %u MiB", path, MEDIA_FILE_MAX >> 20);
      return UAIRT_ERR_INVALID_ARGUMENT;
    }
    if (!buf_append(out, chunk, n)) {
      fclose(file);
      return UAIRT_ERR_OUT_OF_MEMORY;
    }
    total += n;
  }
  fclose(file);
  if (out->len == 0) {
    fail("'%s' is empty", path);
    return UAIRT_ERR_INVALID_ARGUMENT;
  }
  return UAIRT_OK;
}

/* Appends the standard base64 of `data` (with `=` padding, no line breaks). */
static bool base64_append(buf_t* out, const unsigned char* data, size_t n) {
  static const char kAlphabet[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  if (n > (SIZE_MAX - 2) / 3) {
    return false;
  }
  size_t out_len = ((n + 2) / 3) * 4;
  if (out_len > SIZE_MAX - out->len - 1) {
    return false;
  }
  if (out->len + out_len + 1 > out->cap) {
    size_t cap = out->cap ? out->cap : 256;
    while (cap < out->len + out_len + 1) {
      if (cap > SIZE_MAX / 2) {
        return false;
      }
      cap *= 2;
    }
    char* grown = realloc(out->data, cap);
    if (!grown) {
      return false;
    }
    out->data = grown;
    out->cap = cap;
  }
  char* dst = out->data + out->len;
  size_t i = 0;
  while (i + 2 < n) {
    unsigned long v = ((unsigned long)data[i] << 16) | ((unsigned long)data[i + 1] << 8) | (unsigned long)data[i + 2];
    dst[0] = kAlphabet[(v >> 18) & 63];
    dst[1] = kAlphabet[(v >> 12) & 63];
    dst[2] = kAlphabet[(v >> 6) & 63];
    dst[3] = kAlphabet[v & 63];
    dst += 4;
    i += 3;
  }
  if (i + 1 == n) {
    unsigned long v = (unsigned long)data[i] << 16;
    dst[0] = kAlphabet[(v >> 18) & 63];
    dst[1] = kAlphabet[(v >> 12) & 63];
    dst[2] = '=';
    dst[3] = '=';
    dst += 4;
  } else if (i + 2 == n) {
    unsigned long v = ((unsigned long)data[i] << 16) | ((unsigned long)data[i + 1] << 8);
    dst[0] = kAlphabet[(v >> 18) & 63];
    dst[1] = kAlphabet[(v >> 12) & 63];
    dst[2] = kAlphabet[(v >> 6) & 63];
    dst[3] = '=';
    dst += 4;
  }
  out->len += out_len;
  out->data[out->len] = '\0';
  return true;
}

/* The MIME type of an image file from its extension, or NULL. ASCII case-insensitive. */
static const char* image_mime(const char* value) {
  const char* dot = strrchr(value, '.');
  if (!dot) {
    return NULL;
  }
  const char* ext = dot + 1;
  if (ascii_ieq(ext, "png", 3) && ext[3] == '\0') {
    return "image/png";
  }
  if (ascii_ieq(ext, "jpg", 3) && ext[3] == '\0') {
    return "image/jpeg";
  }
  if (ascii_ieq(ext, "jpeg", 4) && ext[4] == '\0') {
    return "image/jpeg";
  }
  if (ascii_ieq(ext, "webp", 4) && ext[4] == '\0') {
    return "image/webp";
  }
  if (ascii_ieq(ext, "gif", 3) && ext[3] == '\0') {
    return "image/gif";
  }
  return NULL;
}

/* The audio format ("wav" or "mp3") from a file extension, or NULL. */
static const char* audio_format(const char* value) {
  const char* dot = strrchr(value, '.');
  if (!dot) {
    return NULL;
  }
  const char* ext = dot + 1;
  if (ascii_ieq(ext, "wav", 3) && ext[3] == '\0') {
    return "wav";
  }
  if (ascii_ieq(ext, "mp3", 3) && ext[3] == '\0') {
    return "mp3";
  }
  return NULL;
}

/* Appends an image_url content part carrying `url` verbatim. */
static uairt_status append_image_url(buf_t* body, const char* url) {
  bool ok = buf_puts(body, "{\"type\":\"image_url\",\"image_url\":{\"url\":") && json_string(body, url) &&
            buf_puts(body, "}}");
  return ok ? UAIRT_OK : UAIRT_ERR_OUT_OF_MEMORY;
}

/* Appends an image content part for `value` (an http(s) URL, a data:image/ URI, or a local file). */
static uairt_status append_image(buf_t* body, const char* value) {
  if (strncmp(value, "http://", 7) == 0 || strncmp(value, "https://", 8) == 0) {
    if (strpbrk(value, "\r\n") || strlen(value) > 8192) {
      fail("image URL must be a single line of at most 8192 characters");
      return UAIRT_ERR_INVALID_ARGUMENT;
    }
    return append_image_url(body, value);
  }
  if (strncmp(value, "data:image/", 11) == 0 && strstr(value, ";base64,")) {
    if (strpbrk(value, "\r\n") || strlen(value) > (64u << 20)) {
      fail("image data URI must be a single line of at most 64 MiB");
      return UAIRT_ERR_INVALID_ARGUMENT;
    }
    return append_image_url(body, value);
  }
  const char* mime = image_mime(value);
  if (!mime) {
    fail("image '%s': use a .png, .jpg, .jpeg, .webp or .gif file, an http(s) URL or a data:image/ URI", value);
    return UAIRT_ERR_INVALID_ARGUMENT;
  }
  buf_t file = {0};
  uairt_status status = read_file(value, &file);
  if (status != UAIRT_OK) {
    buf_free(&file);
    return status;
  }
  buf_t encoded = {0};
  bool ok = buf_puts(&encoded, "data:") && buf_puts(&encoded, mime) && buf_puts(&encoded, ";base64,") &&
            base64_append(&encoded, (const unsigned char*)file.data, file.len);
  buf_free(&file);
  if (!ok) {
    buf_free(&encoded);
    return UAIRT_ERR_OUT_OF_MEMORY;
  }
  status = append_image_url(body, encoded.data);
  buf_free(&encoded);
  return status;
}

/* Appends an input_audio content part for a local .wav or .mp3 file. */
static uairt_status append_audio(buf_t* body, const char* value) {
  const char* format = audio_format(value);
  if (!format) {
    fail("audio '%s': use a .wav or .mp3 file", value);
    return UAIRT_ERR_INVALID_ARGUMENT;
  }
  buf_t file = {0};
  uairt_status status = read_file(value, &file);
  if (status != UAIRT_OK) {
    buf_free(&file);
    return status;
  }
  buf_t encoded = {0};
  bool ok = base64_append(&encoded, (const unsigned char*)file.data, file.len);
  buf_free(&file);
  if (!ok) {
    buf_free(&encoded);
    return UAIRT_ERR_OUT_OF_MEMORY;
  }
  ok = buf_puts(body, "{\"type\":\"input_audio\",\"input_audio\":{\"data\":") && json_string(body, encoded.data) &&
       buf_puts(body, ",\"format\":") && json_string(body, format) && buf_puts(body, "}}");
  buf_free(&encoded);
  return ok ? UAIRT_OK : UAIRT_ERR_OUT_OF_MEMORY;
}

typedef struct {
  int kind; /* 0 image, 1 audio */
  const char* value;
} media_t;

static uairt_status complete(
    void* handle,
    const char* prompt,
    const uairt_option* options,
    size_t num_options,
    uairt_text_callback callback,
    void* user_data) {
  const model_t* model = handle;
  const char* system = NULL;
  const char* temperature = NULL;
  const char* top_p = NULL;
  long max_tokens = 0;
  long seed = 0;
  bool has_seed = false;
  media_t media[MEDIA_MAX];
  size_t n_media = 0;
  for (size_t i = 0; i < num_options; ++i) {
    const char* key = options[i].key;
    const char* value = options[i].value ? options[i].value : "";
    bool ok = true;
    if (strcmp(key, OPTION_SYSTEM) == 0) {
      system = value;
    } else if (strcmp(key, OPTION_MAX_TOKENS) == 0) {
      ok = parse_long(value, 1, INT_MAX, &max_tokens);
    } else if (strcmp(key, OPTION_SEED) == 0) {
      ok = parse_long(value, 0, INT_MAX, &seed);
      has_seed = ok;
    } else if (strcmp(key, OPTION_TEMPERATURE) == 0) {
      ok = parse_real(value, 0.0, 2.0, false, &temperature);
    } else if (strcmp(key, OPTION_TOP_P) == 0) {
      ok = parse_real(value, 0.0, 1.0, true, &top_p);
    } else if (strcmp(key, OPTION_IMAGE) == 0 || strcmp(key, OPTION_AUDIO) == 0) {
      if (n_media >= MEDIA_MAX) {
        fail("at most %d image and audio options per call", MEDIA_MAX);
        return UAIRT_ERR_INVALID_ARGUMENT;
      }
      if (!value[0]) {
        fail("%s must not be empty", key);
        return UAIRT_ERR_INVALID_ARGUMENT;
      }
      media[n_media].kind = strcmp(key, OPTION_AUDIO) == 0 ? 1 : 0;
      media[n_media].value = value;
      ++n_media;
    } else {
      fail("unknown option '%s'", key);
      return UAIRT_ERR_INVALID_ARGUMENT;
    }
    if (!ok) {
      fail("invalid value '%s' for option '%s'", value, key);
      return UAIRT_ERR_INVALID_ARGUMENT;
    }
  }

  buf_t body = {0};
  bool ok = buf_puts(&body, "{\"model\":") && json_string(&body, model->name) && buf_puts(&body, ",\"stream\":true");
  char number[48];
  if (ok && max_tokens) {
    snprintf(number, sizeof(number), ",\"max_tokens\":%ld", max_tokens);
    ok = buf_puts(&body, number);
  }
  if (ok && has_seed) {
    snprintf(number, sizeof(number), ",\"seed\":%ld", seed);
    ok = buf_puts(&body, number);
  }
  if (ok && temperature) {
    ok = buf_puts(&body, ",\"temperature\":") && buf_puts(&body, temperature);
  }
  if (ok && top_p) {
    ok = buf_puts(&body, ",\"top_p\":") && buf_puts(&body, top_p);
  }
  ok = ok && buf_puts(&body, ",\"messages\":[");
  if (ok && system && *system) {
    ok = buf_puts(&body, "{\"role\":\"system\",\"content\":") && json_string(&body, system) && buf_puts(&body, "},");
  }
  ok = ok && buf_puts(&body, "{\"role\":\"user\",\"content\":");
  uairt_status media_status = UAIRT_OK;
  if (ok) {
    if (n_media) {
      ok = buf_puts(&body, "[{\"type\":\"text\",\"text\":") && json_string(&body, prompt) && buf_puts(&body, "}");
      for (size_t i = 0; ok && i < n_media; ++i) {
        ok = buf_puts(&body, ",");
        if (ok) {
          media_status = media[i].kind ? append_audio(&body, media[i].value) : append_image(&body, media[i].value);
          if (media_status != UAIRT_OK) {
            ok = false;
          }
        }
      }
      ok = ok && buf_puts(&body, "]");
    } else {
      ok = json_string(&body, prompt);
    }
  }
  ok = ok && buf_puts(&body, "}]}");
  if (!ok) {
    buf_free(&body);
    return media_status != UAIRT_OK ? media_status : UAIRT_ERR_OUT_OF_MEMORY;
  }

  request_t r = {.stream = true, .body_max = ERROR_BODY_MAX, .callback = callback, .user_data = user_data};
  uairt_status status = perform(model->engine, "/chat/completions", body.data, &r);
  if (status == UAIRT_OK && r.stream_error.len) {
    fail("the server reported an error: %s", r.stream_error.data);
    status = UAIRT_ERR_RUNTIME;
  }
  request_free(&r);
  buf_free(&body);
  return status;
}

static const uairt_text_api kText = {
    .struct_size = sizeof(uairt_text_api),
    .abi_version = UAIRT_TEXT_ABI_VERSION,
    .complete = complete,
};

/* POST {api_root}/embeddings: one text in, the server's first embedding out. */
static uairt_status embed(
    void* handle,
    const char* text,
    const uairt_option* options,
    size_t num_options,
    float* out,
    size_t capacity,
    size_t* out_count) {
  const model_t* model = handle;
  bool normalize = true;
  char dimensions[32] = "";
  for (size_t i = 0; i < num_options; ++i) {
    const char* key = options[i].key;
    const char* value = options[i].value ? options[i].value : "";
    if (strcmp(key, OPTION_NORMALIZE) == 0) {
      if (strcmp(value, "true") == 0 || strcmp(value, "1") == 0) {
        normalize = true;
      } else if (strcmp(value, "false") == 0 || strcmp(value, "0") == 0) {
        normalize = false;
      } else {
        fail("invalid value '%s' for option 'normalize'", value);
        return UAIRT_ERR_INVALID_ARGUMENT;
      }
    } else if (strcmp(key, OPTION_DIMENSIONS) == 0) {
      long value_long = 0;
      if (!parse_long(value, 1, EMBEDDING_MAX, &value_long)) {
        fail("%s must be an integer from 1 to %d, got '%s'", OPTION_DIMENSIONS, EMBEDDING_MAX, value);
        return UAIRT_ERR_INVALID_ARGUMENT;
      }
      snprintf(dimensions, sizeof(dimensions), "%ld", value_long);
    } else if (strcmp(key, OPTION_POOLING) == 0) {
      fail("pooling is chosen by the server; remove the option");
      return UAIRT_ERR_INVALID_ARGUMENT;
    } else {
      fail("unknown option '%s'", key);
      return UAIRT_ERR_INVALID_ARGUMENT;
    }
  }

  buf_t body = {0};
  bool ok = buf_puts(&body, "{\"model\":") && json_string(&body, model->name) && buf_puts(&body, ",\"input\":") &&
            json_string(&body, text);
  if (ok && dimensions[0]) {
    ok = buf_puts(&body, ",\"dimensions\":") && buf_puts(&body, dimensions);
  }
  ok = ok && buf_puts(&body, ",\"encoding_format\":\"float\"}");
  if (!ok) {
    buf_free(&body);
    return UAIRT_ERR_OUT_OF_MEMORY;
  }

  request_t r = {.stream = false, .body_max = MODELS_BODY_MAX};
  uairt_status status = perform(model->engine, "/embeddings", body.data, &r);
  if (status != UAIRT_OK) {
    request_free(&r);
    buf_free(&body);
    return status;
  }

  cursor_t root = {r.body.data ? r.body.data : "", r.body.data ? r.body.data + r.body.len : ""};
  cursor_t data, item, emb;
  bool shape = obj_find(root, "data", &data) && value_is(data, '[') && arr_at(data, 0, &item) &&
               obj_find(item, "embedding", &emb) && value_is(emb, '[');
  size_t n = 0;
  bool too_many = false;
  if (shape) {
    cursor_t c = emb;
    skip_ws(&c);
    ++c.p; /* the '[' */
    skip_ws(&c);
    if (c.p < c.end && *c.p != ']') {
      for (;;) {
        double value = 0.0;
        if (!parse_number(&c, &value)) {
          shape = false;
          break;
        }
        if (n == EMBEDDING_MAX) {
          too_many = true;
          break;
        }
        ++n;
        skip_ws(&c);
        if (c.p >= c.end) {
          shape = false;
          break;
        }
        if (*c.p == ',') {
          ++c.p;
          continue;
        }
        if (*c.p == ']') {
          break;
        }
        shape = false;
        break;
      }
    }
  }
  if (too_many) {
    fail("embedding from the server has more than %d values", EMBEDDING_MAX);
    status = UAIRT_ERR_RUNTIME;
    goto done;
  }
  if (!shape || n == 0) {
    fail("unexpected reply from %s (no data[0].embedding)", model->engine->api_root);
    status = UAIRT_ERR_RUNTIME;
    goto done;
  }

  *out_count = n;
  if (capacity < n) {
    fail("embedding buffer too small: %zu values needed", n);
    status = UAIRT_ERR_INVALID_ARGUMENT;
    goto done;
  }

  /* Second pass over the same, already validated, bytes. */
  cursor_t c = emb;
  skip_ws(&c);
  ++c.p;
  for (size_t i = 0; i < n; ++i) {
    double value = 0.0;
    if (!parse_number(&c, &value)) {
      fail("unexpected reply from %s (no data[0].embedding)", model->engine->api_root);
      status = UAIRT_ERR_RUNTIME;
      goto done;
    }
    out[i] = (float)value;
    if (i + 1 < n) {
      skip_ws(&c);
      if (c.p < c.end && *c.p == ',') {
        ++c.p;
      }
    }
  }

  if (normalize) {
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
      sum += (double)out[i] * (double)out[i];
    }
    sum = sqrt(sum);
    if (sum > 0.0) {
      float scale = (float)(1.0 / sum);
      for (size_t i = 0; i < n; ++i) {
        out[i] *= scale;
      }
    }
  }
  status = UAIRT_OK;

done:
  request_free(&r);
  buf_free(&body);
  return status;
}

static const uairt_embed_api kEmbed = {
    .struct_size = sizeof(uairt_embed_api),
    .abi_version = UAIRT_EMBED_ABI_VERSION,
    .embed = embed,
};

static const uairt_backend_api kApi = {
    .struct_size = sizeof(uairt_backend_api),
    .abi_version = UAIRT_BACKEND_ABI_VERSION,
    .name = "llmserver",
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
    .text = &kText,
    .embed = &kEmbed,
};

UAIRT_API const uairt_backend_api* UAIRT_BACKEND_ENTRY(const uairt_host_api* host) {
  g_host = host;
  return &kApi;
}
