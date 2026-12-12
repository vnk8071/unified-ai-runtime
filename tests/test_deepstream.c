/* SPDX-License-Identifier: Apache-2.0 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <uairt/uairt.h>

static int g_failures;

#define CHECK(cond)                                                              \
  do {                                                                           \
    if (!(cond)) {                                                               \
      fprintf(stderr, "%s:%d: CHECK failed: %s (%s)\n", __FILE__, __LINE__,      \
              #cond, uairt_last_error());                                         \
      ++g_failures;                                                              \
    }                                                                            \
  } while (0)

/* argv[2] is any file that is not an nvinfer config; the test file itself works. */
int main(int argc, char** argv) {
  if (argc != 3) {
    fprintf(stderr, "usage: %s <plugin> <non-config file>\n", argv[0]);
    return 2;
  }
  CHECK(uairt_load_backend_library(argv[1]) == UAIRT_OK);

  uairt_engine* engine = NULL;
  uairt_option bad_option = {"no_such_option", "1"};
  CHECK(uairt_engine_create("deepstream", &bad_option, 1, &engine) == UAIRT_ERR_INVALID_ARGUMENT);
  CHECK(engine == NULL);

  uairt_option only_width = {"width", "640"};
  CHECK(uairt_engine_create("deepstream", &only_width, 1, &engine) == UAIRT_ERR_INVALID_ARGUMENT);
  CHECK(strstr(uairt_last_error(), "width and height") != NULL);

  uairt_option zero_width[2] = {{"width", "0"}, {"height", "480"}};
  CHECK(uairt_engine_create("deepstream", zero_width, 2, &engine) == UAIRT_ERR_INVALID_ARGUMENT);

  uairt_option bad_format[3] = {{"width", "640"}, {"height", "480"}, {"format", "yuv"}};
  CHECK(uairt_engine_create("deepstream", bad_format, 3, &engine) == UAIRT_ERR_INVALID_ARGUMENT);

  uairt_option bad_max[3] = {{"width", "640"}, {"height", "480"}, {"max_detections", "0"}};
  CHECK(uairt_engine_create("deepstream", bad_max, 3, &engine) == UAIRT_ERR_INVALID_ARGUMENT);

  uairt_option bad_gpu[3] = {{"width", "640"}, {"height", "480"}, {"gpu", "-1"}};
  CHECK(uairt_engine_create("deepstream", bad_gpu, 3, &engine) == UAIRT_ERR_INVALID_ARGUMENT);

  uairt_option good[2] = {{"width", "640"}, {"height", "480"}};
  CHECK(uairt_engine_create("deepstream", good, 2, &engine) == UAIRT_OK);
  if (!engine) {
    return 1;
  }

  uairt_model* model = NULL;
  uairt_model_source missing = {.struct_size = sizeof(missing), .path = "/no/such/config.txt"};
  CHECK(uairt_model_load(engine, &missing, &model) == UAIRT_ERR_IO);
  CHECK(strstr(uairt_last_error(), "/no/such/config.txt") != NULL);

  char garbage[64] = {1, 2, 3};
  uairt_model_source from_memory = {.struct_size = sizeof(from_memory), .data = garbage, .size = sizeof(garbage)};
  CHECK(uairt_model_load(engine, &from_memory, &model) == UAIRT_ERR_UNSUPPORTED);

  uairt_model_source not_a_config = {.struct_size = sizeof(not_a_config), .path = argv[2]};
  CHECK(uairt_model_load(engine, &not_a_config, &model) == UAIRT_ERR_INCOMPATIBLE_MODEL);

  const char* config_path = getenv("UAIRT_DEEPSTREAM_TEST_CONFIG");
  if (config_path) {
    uairt_model_source config = {.struct_size = sizeof(config), .path = config_path};
    CHECK(uairt_model_load(engine, &config, &model) == UAIRT_OK);
    if (model) {
      CHECK(uairt_model_num_inputs(model) == 1);
      CHECK(uairt_model_num_outputs(model) == 2);

      uairt_tensor info;
      uairt_tensor_init(&info);
      CHECK(uairt_model_input_info(model, 0, &info) == UAIRT_OK);
      CHECK(info.dtype == UAIRT_DTYPE_UINT8 && info.rank == 4);
      CHECK(info.dims[0] == 1 && info.dims[1] == 480 && info.dims[2] == 640 && info.dims[3] == 3);
      CHECK(info.name && strcmp(info.name, "image") == 0);

      uairt_tensor_init(&info);
      CHECK(uairt_model_output_info(model, 0, &info) == UAIRT_OK);
      CHECK(info.dtype == UAIRT_DTYPE_FLOAT32 && info.rank == 2);
      CHECK(info.dims[0] == 100 && info.dims[1] == 6);
      CHECK(info.name && strcmp(info.name, "detections") == 0);

      uairt_tensor_init(&info);
      CHECK(uairt_model_output_info(model, 1, &info) == UAIRT_OK);
      CHECK(info.dtype == UAIRT_DTYPE_INT32 && info.rank == 1);
      CHECK(info.dims[0] == 1);
      CHECK(info.name && strcmp(info.name, "num_detections") == 0);

      unsigned char* pixels = calloc((size_t)480 * 640 * 3, 1);
      float* detections = calloc((size_t)100 * 6, sizeof(float));
      int32_t count = -1;
      if (pixels && detections) {
        uairt_tensor input;
        uairt_tensor_init(&input);
        input.dtype = UAIRT_DTYPE_UINT8;
        input.rank = 4;
        input.dims[0] = 1;
        input.dims[1] = 480;
        input.dims[2] = 640;
        input.dims[3] = 3;
        input.data = pixels;
        input.nbytes = (size_t)480 * 640 * 3;

        uairt_tensor outputs[2];
        uairt_tensor_init(&outputs[0]);
        outputs[0].dtype = UAIRT_DTYPE_FLOAT32;
        outputs[0].rank = 2;
        outputs[0].dims[0] = 100;
        outputs[0].dims[1] = 6;
        outputs[0].data = detections;
        outputs[0].nbytes = (size_t)100 * 6 * sizeof(float);

        uairt_tensor_init(&outputs[1]);
        outputs[1].dtype = UAIRT_DTYPE_INT32;
        outputs[1].rank = 1;
        outputs[1].dims[0] = 1;
        outputs[1].data = &count;
        outputs[1].nbytes = sizeof(count);

        CHECK(uairt_model_run(model, &input, 1, outputs, 2) == UAIRT_OK);
        CHECK(count >= 0 && count <= 100);
      }
      free(pixels);
      free(detections);
      uairt_model_destroy(model);
    }
  }

  uairt_engine_destroy(engine);
  if (g_failures) {
    fprintf(stderr, "%d check(s) failed\n", g_failures);
    return 1;
  }
  puts("all deepstream error-path checks passed");
  return 0;
}
