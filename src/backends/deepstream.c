/* SPDX-License-Identifier: Apache-2.0 */
/*
 * NVIDIA DeepStream backend, built as a loadable plugin (Linux only).
 * One image in, detections out, through a real DeepStream nvinfer pipeline. The model is an nvinfer
 * config file (.txt), the same file deepstream-app uses: it names the ONNX/engine, the custom bbox
 * parser library, thresholds and the class count. GStreamer and DeepStream come from your own
 * installation (DEEPSTREAM_ROOT).
 */
#define _POSIX_C_SOURCE 200809L
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

#include <gst/gst.h>
#include <gst/app/gstappsrc.h>
#include <gst/app/gstappsink.h>
#include <gst/video/video.h>

#include "gstnvdsmeta.h" /* DeepStream: NvDsBatchMeta, gst_buffer_get_nvds_batch_meta */

#include "common.h"

static const uairt_host_api* g_host;

#define fail(...) uairt_backend_fail(g_host, __VA_ARGS__)

#define DEFAULT_MAX_DETECTIONS 100

/* GStreamer is initialised once per process: a plugin may be loaded more than once. */
static pthread_once_t g_gst_once = PTHREAD_ONCE_INIT;
static GError* g_gst_error;

static void init_gst(void) {
  gst_init_check(NULL, NULL, &g_gst_error);
}

typedef struct {
  int width;
  int height;
  int max_detections;
  int gpu;
  int bgr; /* 0 = rgb, 1 = bgr */
} DeepStreamEngine;

typedef struct {
  int width;
  int height;
  int max_detections;
  int gpu;
  int bgr;
  GstElement* pipeline;
  GstElement* appsrc;
  GstElement* appsink;
  GstBus* bus;
  GstVideoInfo info;
  guint64 frame_index;
  pthread_mutex_t mutex;
} DeepStreamModel;

static uairt_status parse_int_option(const char* value, long min, long max, long* out) {
  char* end = NULL;
  long v = value ? strtol(value, &end, 10) : min - 1;
  if (!value || *end != '\0' || v < min || v > max) {
    return UAIRT_ERR_INVALID_ARGUMENT;
  }
  *out = v;
  return UAIRT_OK;
}

static uairt_status check_deepstream_elements(void) {
  static const char* const elements[] = {"nvinfer", "nvstreammux", "nvvideoconvert"};
  for (size_t i = 0; i < sizeof(elements) / sizeof(elements[0]); ++i) {
    GstElementFactory* factory = gst_element_factory_find(elements[i]);
    if (!factory) {
      fail("DeepStream GStreamer element '%s' not found (is DeepStream installed and GST_PLUGIN_PATH set?)",
           elements[i]);
      return UAIRT_ERR_BACKEND_UNAVAILABLE;
    }
    gst_object_unref(factory);
  }
  return UAIRT_OK;
}

static uairt_status create_engine(
    const uairt_option* options,
    size_t num_options,
    void** out_engine) {
  int width = 0;
  int height = 0;
  int have_width = 0;
  int have_height = 0;
  long max_detections = DEFAULT_MAX_DETECTIONS;
  long gpu = 0;
  int bgr = 0;

  for (size_t i = 0; i < num_options; ++i) {
    const char* key = options[i].key;
    const char* value = options[i].value;
    if (strcmp(key, "width") == 0) {
      long v = 0;
      if (parse_int_option(value, 1, 100000000, &v) != UAIRT_OK) {
        fail("width must be a positive integer");
        return UAIRT_ERR_INVALID_ARGUMENT;
      }
      width = (int)v;
      have_width = 1;
    } else if (strcmp(key, "height") == 0) {
      long v = 0;
      if (parse_int_option(value, 1, 100000000, &v) != UAIRT_OK) {
        fail("height must be a positive integer");
        return UAIRT_ERR_INVALID_ARGUMENT;
      }
      height = (int)v;
      have_height = 1;
    } else if (strcmp(key, "max_detections") == 0) {
      long v = 0;
      if (parse_int_option(value, 1, 10000, &v) != UAIRT_OK) {
        fail("max_detections must be an integer between 1 and 10000");
        return UAIRT_ERR_INVALID_ARGUMENT;
      }
      max_detections = v;
    } else if (strcmp(key, "gpu") == 0) {
      long v = 0;
      if (parse_int_option(value, 0, 100000000, &v) != UAIRT_OK) {
        fail("gpu must be a non-negative device index");
        return UAIRT_ERR_INVALID_ARGUMENT;
      }
      gpu = v;
    } else if (strcmp(key, "format") == 0) {
      if (!value || (strcmp(value, "rgb") != 0 && strcmp(value, "bgr") != 0)) {
        fail("format must be 'rgb' or 'bgr'");
        return UAIRT_ERR_INVALID_ARGUMENT;
      }
      bgr = strcmp(value, "bgr") == 0;
    } else {
      fail("unknown option '%s'", key);
      return UAIRT_ERR_INVALID_ARGUMENT;
    }
  }

  if (!have_width || !have_height) {
    fail("width and height are required");
    return UAIRT_ERR_INVALID_ARGUMENT;
  }

  pthread_once(&g_gst_once, init_gst);
  if (g_gst_error) {
    fail("%s", g_gst_error->message);
    return UAIRT_ERR_BACKEND_UNAVAILABLE;
  }

  uairt_status status = check_deepstream_elements();
  if (status != UAIRT_OK) {
    return status;
  }

  DeepStreamEngine* engine = calloc(1, sizeof(*engine));
  if (!engine) {
    return UAIRT_ERR_OUT_OF_MEMORY;
  }
  engine->width = width;
  engine->height = height;
  engine->max_detections = (int)max_detections;
  engine->gpu = (int)gpu;
  engine->bgr = bgr;
  *out_engine = engine;
  return UAIRT_OK;
}

static void destroy_engine(void* engine_handle) {
  free(engine_handle);
}

static uairt_status load_model(void* engine_handle, const uairt_model_source* source, void** out_model) {
  const DeepStreamEngine* engine = (const DeepStreamEngine*)engine_handle;
  const char* path = source->path;
  if (!path) {
    fail("deepstream needs an nvinfer config file path");
    return UAIRT_ERR_UNSUPPORTED;
  }
  if (!uairt_backend_file_exists(path)) {
    fail("cannot open %s", path);
    return UAIRT_ERR_IO;
  }

  DeepStreamModel* model = calloc(1, sizeof(*model));
  if (!model) {
    return UAIRT_ERR_OUT_OF_MEMORY;
  }
  model->width = engine->width;
  model->height = engine->height;
  model->max_detections = engine->max_detections;
  model->gpu = engine->gpu;
  model->bgr = engine->bgr;

  if (pthread_mutex_init(&model->mutex, NULL) != 0) {
    fail("could not create the deepstream run mutex");
    free(model);
    return UAIRT_ERR_OUT_OF_MEMORY;
  }

  const char* fmt = model->bgr ? "BGR" : "RGB";
  uairt_status status = UAIRT_OK;
  if (!gst_video_info_set_format(&model->info,
          model->bgr ? GST_VIDEO_FORMAT_BGR : GST_VIDEO_FORMAT_RGB,
          model->width, model->height)) {
    fail("cannot describe a %dx%d %s frame", model->width, model->height, fmt);
    status = UAIRT_ERR_INVALID_ARGUMENT;
    goto done;
  }

  char desc[1024];
  snprintf(desc, sizeof(desc),
      "appsrc name=src format=time is-live=false block=true "
      "caps=video/x-raw,format=%s,width=%d,height=%d,framerate=0/1 "
      "! nvvideoconvert gpu-id=%d ! video/x-raw(memory:NVMM),format=RGBA "
      "! mux.sink_0 nvstreammux name=mux batch-size=1 width=%d height=%d gpu-id=%d "
      "live-source=0 batched-push-timeout=40000 "
      "! nvinfer name=infer gpu-id=%d batch-size=1 unique-id=1 "
      "! appsink name=sink sync=false max-buffers=1 drop=false emit-signals=false",
      fmt, model->width, model->height, model->gpu,
      model->width, model->height, model->gpu, model->gpu);

  GError* err = NULL;
  model->pipeline = gst_parse_launch(desc, &err);
  if (!model->pipeline) {
    fail("%s", err && err->message ? err->message : "could not parse the pipeline");
    if (err) {
      g_error_free(err);
    }
    status = UAIRT_ERR_BACKEND_UNAVAILABLE;
    goto done;
  }

  model->appsrc = gst_bin_get_by_name(GST_BIN(model->pipeline), "src");
  model->appsink = gst_bin_get_by_name(GST_BIN(model->pipeline), "sink");
  model->bus = gst_element_get_bus(model->pipeline);
  GstElement* infer = gst_bin_get_by_name(GST_BIN(model->pipeline), "infer");

  if (!model->appsrc || !model->appsink || !model->bus || !infer) {
    fail("the deepstream pipeline is missing an element");
    if (infer) {
      gst_object_unref(infer);
    }
    status = UAIRT_ERR_RUNTIME;
    goto done;
  }

  /* Set the config path via g_object_set, not in the launch string: paths may contain spaces. */
  g_object_set(infer, "config-file-path", path, NULL);
  gst_object_unref(infer);

  GstStateChangeReturn ret = gst_element_set_state(model->pipeline, GST_STATE_PLAYING);
  if (ret == GST_STATE_CHANGE_FAILURE) {
    GstMessage* msg = gst_bus_timed_pop_filtered(model->bus, 0, GST_MESSAGE_ERROR);
    if (msg) {
      GError* gerr = NULL;
      gchar* debug = NULL;
      gst_message_parse_error(msg, &gerr, &debug);
      fail("nvinfer rejected %s: %s (%s)", path,
           gerr && gerr->message ? gerr->message : "unknown error",
           debug ? debug : "");
      if (gerr) {
        g_error_free(gerr);
      }
      g_free(debug);
      gst_message_unref(msg);
    } else {
      fail("nvinfer rejected %s: no error message", path);
    }
    status = UAIRT_ERR_INCOMPATIBLE_MODEL;
    goto done;
  }

  *out_model = model;
  return UAIRT_OK;

done:
  if (model->pipeline) {
    gst_element_set_state(model->pipeline, GST_STATE_NULL);
    if (model->bus) {
      gst_object_unref(model->bus);
    }
    if (model->appsink) {
      gst_object_unref(model->appsink);
    }
    if (model->appsrc) {
      gst_object_unref(model->appsrc);
    }
    gst_object_unref(model->pipeline);
  }
  pthread_mutex_destroy(&model->mutex);
  free(model);
  return status;
}

static void destroy_model(void* model_handle) {
  DeepStreamModel* model = (DeepStreamModel*)model_handle;
  if (!model) {
    return;
  }
  if (model->appsrc) {
    gst_app_src_end_of_stream(GST_APP_SRC(model->appsrc));
  }
  if (model->pipeline) {
    gst_element_set_state(model->pipeline, GST_STATE_NULL);
    if (model->bus) {
      gst_object_unref(model->bus);
    }
    if (model->appsink) {
      gst_object_unref(model->appsink);
    }
    if (model->appsrc) {
      gst_object_unref(model->appsrc);
    }
    gst_object_unref(model->pipeline);
  }
  pthread_mutex_destroy(&model->mutex);
  free(model);
}

static size_t num_inputs(const void* model) {
  (void)model;
  return 1;
}

static size_t num_outputs(const void* model) {
  (void)model;
  return 2;
}

static uairt_status input_info(const void* model_handle, size_t index, uairt_tensor* out) {
  const DeepStreamModel* model = (const DeepStreamModel*)model_handle;
  if (index != 0) {
    fail("the deepstream backend has a single input");
    return UAIRT_ERR_INVALID_ARGUMENT;
  }
  out->dtype = UAIRT_DTYPE_UINT8;
  out->rank = 4;
  out->dims[0] = 1;
  out->dims[1] = model->height;
  out->dims[2] = model->width;
  out->dims[3] = 3;
  out->name = "image";
  return UAIRT_OK;
}

static uairt_status output_info(const void* model_handle, size_t index, uairt_tensor* out) {
  const DeepStreamModel* model = (const DeepStreamModel*)model_handle;
  if (index == 0) {
    out->dtype = UAIRT_DTYPE_FLOAT32;
    out->rank = 2;
    out->dims[0] = model->max_detections;
    out->dims[1] = 6;
    out->name = "detections";
  } else if (index == 1) {
    out->dtype = UAIRT_DTYPE_INT32;
    out->rank = 1;
    out->dims[0] = 1;
    out->name = "num_detections";
  } else {
    fail("the deepstream backend has two outputs");
    return UAIRT_ERR_INVALID_ARGUMENT;
  }
  return UAIRT_OK;
}

static uairt_status run(
    void* model_handle,
    const uairt_tensor* inputs,
    size_t num_inputs,
    uairt_tensor* outputs,
    size_t num_outputs) {
  (void)num_inputs;
  (void)num_outputs;
  DeepStreamModel* model = (DeepStreamModel*)model_handle;

  pthread_mutex_lock(&model->mutex);

  GstBuffer* buffer = gst_buffer_new_allocate(NULL, GST_VIDEO_INFO_SIZE(&model->info), NULL);
  if (!buffer) {
    pthread_mutex_unlock(&model->mutex);
    fail("could not allocate the input GStreamer buffer");
    return UAIRT_ERR_RUNTIME;
  }

  GstMapInfo map;
  if (!gst_buffer_map(buffer, &map, GST_MAP_WRITE)) {
    gst_buffer_unref(buffer);
    pthread_mutex_unlock(&model->mutex);
    fail("could not map the input GStreamer buffer");
    return UAIRT_ERR_RUNTIME;
  }

  /* Copy row by row: GStreamer pads RGB/BGR rows to a 4-byte stride, so one memcpy is wrong when
   * width * 3 % 4 != 0. The source stride is exactly width * 3 bytes. */
  const guint8* src = (const guint8*)inputs[0].data;
  guint8* dst = (guint8*)map.data;
  gsize src_stride = (gsize)model->width * 3;
  gsize dst_stride = (gsize)GST_VIDEO_INFO_PLANE_STRIDE(&model->info, 0);
  for (int y = 0; y < model->height; ++y) {
    memcpy(dst + (gsize)y * dst_stride, src + (gsize)y * src_stride, src_stride);
  }
  gst_buffer_unmap(buffer, &map);

  GST_BUFFER_PTS(buffer) = model->frame_index * GST_SECOND / 30;
  GST_BUFFER_DURATION(buffer) = GST_SECOND / 30;
  ++model->frame_index;

  /* gst_app_src_push_buffer takes ownership of the buffer. */
  GstFlowReturn flow = gst_app_src_push_buffer(GST_APP_SRC(model->appsrc), buffer);
  if (flow != GST_FLOW_OK) {
    pthread_mutex_unlock(&model->mutex);
    fail("pushing the frame into the deepstream pipeline failed");
    return UAIRT_ERR_RUNTIME;
  }

  GstSample* sample = gst_app_sink_try_pull_sample(GST_APP_SINK(model->appsink), 300 * GST_SECOND);
  if (!sample) {
    GstMessage* msg = gst_bus_timed_pop_filtered(model->bus, 0, GST_MESSAGE_ERROR);
    if (msg) {
      GError* gerr = NULL;
      gchar* debug = NULL;
      gst_message_parse_error(msg, &gerr, &debug);
      fail("%s", gerr && gerr->message ? gerr->message : "nvinfer reported an error");
      if (gerr) {
        g_error_free(gerr);
      }
      g_free(debug);
      gst_message_unref(msg);
    } else {
      fail("timed out waiting for nvinfer");
    }
    pthread_mutex_unlock(&model->mutex);
    return UAIRT_ERR_RUNTIME;
  }

  GstBuffer* outbuf = gst_sample_get_buffer(sample);
  NvDsBatchMeta* batch = gst_buffer_get_nvds_batch_meta(outbuf);
  if (!batch) {
    gst_sample_unref(sample);
    pthread_mutex_unlock(&model->mutex);
    fail("no DeepStream batch meta on the output buffer");
    return UAIRT_ERR_RUNTIME;
  }

  float* detections = (float*)outputs[0].data;
  int32_t* num_detections = (int32_t*)outputs[1].data;
  int count = 0;
  for (GList* f = batch->frame_meta_list; f; f = f->next) {
    NvDsFrameMeta* frame = (NvDsFrameMeta*)f->data;
    for (GList* o = frame->obj_meta_list; o; o = o->next) {
      if (count >= model->max_detections) {
        break;
      }
      NvDsObjectMeta* obj = (NvDsObjectMeta*)o->data;
      float* row = detections + (size_t)count * 6;
      /* Coordinates are in input pixels: the muxer resolution equals the input size. */
      row[0] = obj->rect_params.left;
      row[1] = obj->rect_params.top;
      row[2] = obj->rect_params.left + obj->rect_params.width;
      row[3] = obj->rect_params.top + obj->rect_params.height;
      row[4] = obj->confidence;
      row[5] = (float)obj->class_id;
      ++count;
    }
    if (count >= model->max_detections) {
      break;
    }
  }
  for (size_t i = (size_t)count * 6; i < (size_t)model->max_detections * 6; ++i) {
    detections[i] = 0.0f;
  }
  *num_detections = count;

  gst_sample_unref(sample);
  pthread_mutex_unlock(&model->mutex);
  return UAIRT_OK;
}

static const uairt_backend_api kApi = {
    .struct_size = sizeof(uairt_backend_api),
    .abi_version = UAIRT_BACKEND_ABI_VERSION,
    .name = "deepstream",
    .supported_domains = UAIRT_MEM_HOST,
    .create_engine = create_engine,
    .destroy_engine = destroy_engine,
    .load_model = load_model,
    .destroy_model = destroy_model,
    .num_inputs = num_inputs,
    .num_outputs = num_outputs,
    .input_info = input_info,
    .output_info = output_info,
    .run = run,
};

UAIRT_API const uairt_backend_api* UAIRT_BACKEND_ENTRY(const uairt_host_api* host) {
  g_host = host;
  return &kApi;
}
