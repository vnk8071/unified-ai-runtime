# SPDX-License-Identifier: Apache-2.0
"""Compares UAIRT's DeepStream backend with deepstream-app on the same model, config and video.

Every frame is decoded once to packed RGB and run through UAIRT (one engine, one model) and through
deepstream-app with a KITTI dump; boxes are then matched per frame (same class only, greedy by
descending score, IoU >= 0.9). Boxes either side near the config's threshold can flip between the
two colour paths, so unmatched borderline boxes are reported and left out of recall/precision. Needs
a DeepStream installation (deepstream-app and gst-launch-1.0 on PATH) and numpy; no cv2.

    python tests/compare_with_deepstream.py libuairt.so libuairt_backend_deepstream.so config.txt video.mp4 1280x960
"""
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

BORDERLINE_MARGIN = 0.05


def decode_frames(video, width, height, out_path):
    subprocess.run(
        ["gst-launch-1.0", "-q", "filesrc", f"location={video}", "!", "decodebin", "!",
         "nvvideoconvert", "!", f"video/x-raw,format=RGBA,width={width},height={height}", "!",
         "videoconvert", "!", "video/x-raw,format=RGB", "!",
         "filesink", f"location={out_path}"],
        check=True)


def run_uairt(uairt, plugin, config, frames, width, height):
    uairt.load_backend_library(plugin)
    engine = uairt.Engine("deepstream", width=width, height=height)
    model = engine.load_model(config)
    try:
        detections = []
        for frame in frames:
            dets, n = model.run(frame.reshape(1, height, width, 3))
            detections.append([(float(d[0]), float(d[1]), float(d[2]), float(d[3]),
                                float(d[4]), int(d[5])) for d in dets[: int(n[0])]])
        return detections
    finally:
        model.close()
        engine.close()


def find_labelfile(config):
    for line in Path(config).read_text().splitlines():
        key, sep, value = line.partition("=")
        if sep and key.strip() == "labelfile-path":
            path = Path(value.strip())
            if not path.is_absolute():
                path = Path(config).parent / path
            return str(path.resolve())
    raise SystemExit(f"no labelfile-path= in nvinfer config {config}")


def find_threshold(config):
    for line in Path(config).read_text().splitlines():
        key, sep, value = line.partition("=")
        if sep and key.strip() == "pre-cluster-threshold":
            try:
                return float(value.strip())
            except ValueError:
                break
    return 0.25


def read_labels(path):
    labels = []
    for line in Path(path).read_text().splitlines():
        for part in line.split(";"):
            part = part.strip()
            if part:
                labels.append(part)
    return labels


def write_app_config(app_txt, kitti_dir, video, width, height, config):
    app_txt.write_text(
        "[application]\n"
        "enable-perf-measurement=0\n"
        f"gie-kitti-output-dir={kitti_dir}\n"
        "[tiled-display]\n"
        "enable=0\n"
        "[source0]\n"
        "enable=1\n"
        "type=3\n"
        f"uri=file://{video}\n"
        "num-sources=1\n"
        "gpu-id=0\n"
        "[streammux]\n"
        "gpu-id=0\n"
        "live-source=0\n"
        "batch-size=1\n"
        "batched-push-timeout=40000\n"
        f"width={width}\n"
        f"height={height}\n"
        "[osd]\n"
        "enable=0\n"
        "[sink0]\n"
        "enable=1\n"
        "type=1\n"
        "sync=0\n"
        "[primary-gie]\n"
        "enable=1\n"
        "gie-unique-id=1\n"
        "gpu-id=0\n"
        "batch-size=1\n"
        "interval=0\n"
        f"config-file={config}\n"
        "[tests]\n"
        "file-loop=0\n")


def parse_kitti(kitti_dir, labels):
    ref = {}
    for path in kitti_dir.glob("*.txt"):
        index = int(re.findall(r"\d+", path.name)[-1])
        detections = []
        for line in path.read_text().splitlines():
            fields = line.split()
            if len(fields) < 16:
                continue
            detections.append((float(fields[4]), float(fields[5]), float(fields[6]),
                               float(fields[7]), float(fields[15]),
                               labels.index(fields[0]) if fields[0] in labels else -1))
        ref[index] = detections
    return ref


def iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    denom = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / denom if denom > 0 else 0.0


def match_frame(ua, ref):
    matches = []
    used = set()
    for i in sorted(range(len(ua)), key=lambda k: -ua[k][4]):
        best = -1
        best_iou = 0.9
        for j in range(len(ref)):
            if j in used or ref[j][5] != ua[i][5]:
                continue
            value = iou(ua[i], ref[j])
            if value > best_iou:
                best_iou = value
                best = j
        if best >= 0:
            used.add(best)
            matches.append((i, best, best_iou))
    return matches


def compare_and_report(n_frames, ua, ref, threshold):
    reasons = []
    ref_count = max(ref) + 1 if ref else 0
    if n_frames != ref_count:
        reasons.append(f"frame counts differ (ua {n_frames}, deepstream-app {ref_count})")

    ua_total = sum(len(frame) for frame in ua)
    ref_total = sum(len(frame) for frame in ref.values())
    if ref_total == 0:
        reasons.append("deepstream-app reported no detections")

    distinct = set()
    for frame in ua:
        for d in frame:
            distinct.add((round(d[0]), round(d[1]), round(d[2]), round(d[3])))
    for frame in ref.values():
        for d in frame:
            distinct.add((round(d[0]), round(d[1]), round(d[2]), round(d[3])))
    if len(distinct) < 2:
        reasons.append("outputs are constant (fewer than 2 distinct boxes)")

    matched = 0
    ious = []
    diffs = []
    unmatched_ua = []
    unmatched_ref = []
    for i in range(n_frames):
        frame_matches = match_frame(ua[i], ref.get(i, []))
        ua_hit = {j[0] for j in frame_matches}
        ref_hit = {j[1] for j in frame_matches}
        for mi, mj, value in frame_matches:
            matched += 1
            ious.append(value)
            diffs.append(abs(ua[i][mi][4] - ref.get(i, [])[mj][4]))
        unmatched_ua += [d[4] for k, d in enumerate(ua[i]) if k not in ua_hit]
        unmatched_ref += [d[4] for k, d in enumerate(ref.get(i, [])) if k not in ref_hit]

    cutoff = threshold + BORDERLINE_MARGIN
    borderline_ua = sum(1 for score in unmatched_ua if score < cutoff)
    borderline_ref = sum(1 for score in unmatched_ref if score < cutoff)
    missed_ua = len(unmatched_ua) - borderline_ua
    missed_ref = len(unmatched_ref) - borderline_ref

    recall = matched / (ref_total - borderline_ref) if ref_total - borderline_ref else 0.0
    precision = matched / (ua_total - borderline_ua) if ua_total - borderline_ua else 0.0
    mean_iou = sum(ious) / len(ious) if ious else 0.0
    min_iou = min(ious) if ious else 0.0
    mean_diff = sum(diffs) / len(diffs) if diffs else 0.0
    max_diff = max(diffs) if diffs else 0.0

    print(f"frames compared: {n_frames}")
    print(f"UAIRT detections: {ua_total}")
    print(f"deepstream-app detections: {ref_total}")
    print(f"matched: {matched}, unmatched uairt: {ua_total - matched}, "
          f"unmatched reference: {ref_total - matched}")
    print(f"borderline unmatched: uairt {borderline_ua}, reference {borderline_ref} "
          f"(score < {cutoff:.4f})")
    print(f"IoU: mean {mean_iou:.4f}, min {min_iou:.4f}")
    print(f"score diff: mean {mean_diff:.4f}, max {max_diff:.4f}")

    if missed_ref > 0 or missed_ua > 0:
        print(f"unmatched beyond borderline: uairt {missed_ua}, reference {missed_ref}")

    if recall < 0.95:
        reasons.append(f"recall {recall:.4f} < 0.95")
    if precision < 0.95:
        reasons.append(f"precision {precision:.4f} < 0.95")
    if mean_diff > 0.02:
        reasons.append(f"mean score diff {mean_diff:.4f} > 0.02")

    if reasons:
        print("FAIL: " + "; ".join(reasons))
        return 1
    print("PASS")
    return 0


def main(argv):
    if len(argv) != 5:
        print("usage: python tests/compare_with_deepstream.py <libuairt.so> "
              "<libuairt_backend_deepstream.so> <nvinfer config.txt> <video.mp4> <width>x<height>",
              file=sys.stderr)
        return 2
    lib, plugin, config, video, size = argv
    if "x" not in size:
        print(f"invalid size '{size}'; expected <width>x<height>", file=sys.stderr)
        return 2
    width, height = (int(part) for part in size.split("x", 1))
    if width <= 0 or height <= 0:
        print(f"invalid size '{size}'", file=sys.stderr)
        return 2
    if width % 4 != 0:
        print(f"width must be a multiple of 4 (got {width})", file=sys.stderr)
        return 2

    repo = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(repo / "bindings" / "python"))
    os.environ["UAIRT_LIBRARY"] = lib
    import uairt  # noqa: E402  (after UAIRT_LIBRARY is set and bindings/python is on sys.path)

    config = str(Path(config).resolve())
    video = str(Path(video).resolve())

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        frames_path = tmp / "frames.rgb"
        decode_frames(video, width, height, frames_path)
        frame_bytes = width * height * 3
        n_frames, remainder = divmod(frames_path.stat().st_size, frame_bytes)
        if remainder != 0 or n_frames < 1:
            print(f"decoded buffer is {frames_path.stat().st_size} bytes, not a whole number of "
                  f"{width}x{height}x3 frames", file=sys.stderr)
            return 2
        frames = np.fromfile(frames_path, dtype=np.uint8).reshape(n_frames, height, width, 3)

        ua = run_uairt(uairt, plugin, config, frames, width, height)

        labels = read_labels(find_labelfile(config))
        kitti_dir = tmp / "kitti"
        kitti_dir.mkdir()
        app_txt = tmp / "app.txt"
        write_app_config(app_txt, kitti_dir, video, width, height, config)
        subprocess.run(["deepstream-app", "-c", str(app_txt)], check=True, timeout=600)
        ref = parse_kitti(kitti_dir, labels)

        return compare_and_report(n_frames, ua, ref, find_threshold(config))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
