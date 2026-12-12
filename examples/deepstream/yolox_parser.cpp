// SPDX-License-Identifier: Apache-2.0
// nvinfer bbox parser for the raw YOLOX head [1, 8400, 5 + C] (strides 8/16/32),
// matching edge-ai's decode_yolox_raw. Boxes are returned in network input pixels.
#include "nvdsinfer_custom_impl.h"
#include <cmath>
#include <vector>

static inline float sigm(float x) { return 1.f / (1.f + std::exp(-x)); }

extern "C" bool NvDsInferParseYoloX(
    std::vector<NvDsInferLayerInfo> const& outs, NvDsInferNetworkInfo const& net,
    NvDsInferParseDetectionParams const& p, std::vector<NvDsInferObjectDetectionInfo>& objs) {
  if (outs.empty()) return false;
  const float* d = static_cast<const float*>(outs[0].buffer);
  const int nc = p.numClassesConfigured;
  const int strides[3] = {8, 16, 32};
  int idx = 0;
  for (int st : strides) {
    const int gh = net.height / st, gw = net.width / st;
    for (int y = 0; y < gh; ++y)
      for (int x = 0; x < gw; ++x, ++idx) {
        const float* r = d + static_cast<size_t>(idx) * (nc + 5);
        float obj = r[4];
        if (obj < 0.f || obj > 1.f) obj = sigm(obj);
        int best = 0;
        float bs = r[5];
        for (int c = 1; c < nc; ++c)
          if (r[5 + c] > bs) { bs = r[5 + c]; best = c; }
        if (bs < 0.f || bs > 1.f) bs = sigm(bs);
        const float conf = obj * bs;
        const float th = best < (int)p.perClassPreclusterThreshold.size()
                             ? p.perClassPreclusterThreshold[best] : 0.25f;
        if (conf < th) continue;
        const float cx = (r[0] + x) * st, cy = (r[1] + y) * st;
        const float w = std::exp(r[2]) * st, h = std::exp(r[3]) * st;
        NvDsInferObjectDetectionInfo o{};
        o.classId = best;
        o.detectionConfidence = conf;
        o.left = std::fmax(cx - w / 2.f, 0.f);
        o.top = std::fmax(cy - h / 2.f, 0.f);
        o.width = std::fmin(cx + w / 2.f, (float)net.width) - o.left;
        o.height = std::fmin(cy + h / 2.f, (float)net.height) - o.top;
        if (o.width <= 0.f || o.height <= 0.f) continue;
        objs.push_back(o);
      }
  }
  return true;
}
CHECK_CUSTOM_PARSE_FUNC_PROTOTYPE(NvDsInferParseYoloX);
