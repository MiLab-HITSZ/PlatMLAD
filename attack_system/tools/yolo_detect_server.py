# -*- coding: utf-8 -*-
"""YOLO 检测桥接服务（在旧 py36 环境运行，只读引用 yolo_master）。

平台主进程（py310，无 TensorFlow）通过子进程方式调用本脚本：
  - 启动后加载 Keras YOLOv3（VOC 权重），向 stdout 打印一行 {"ready": true}
  - 之后按行读取 stdin 的 JSON：{"id": <int>, "image": "<图片绝对路径>"}
  - 每行回复一个 JSON：{"id": <int>, "boxes": [[label, left, top, right, bottom], ...]}
    出错时回复 {"id": <int>, "error": "<message>"}

用法（由平台自动拉起，无需手工运行）：
  <py36-python> tools/yolo_detect_server.py --yolo-root /home/czj/mlblack/NEW/yolo_master --gpu 0

兼容 Python 3.6（服务器 py36 环境：TF 1.14 + Keras 2.2.5）。
"""

from __future__ import print_function

import argparse
import json
import os
import sys


def _build_yolo(yolo_root, weights, classes_path, anchors_path, score, iou, image_size):
    sys.path.insert(0, yolo_root)
    import numpy as np
    from keras import backend as K
    from keras.layers import Input
    from keras.models import load_model

    from yolo3.model import tiny_yolo_body, yolo_body, yolo_eval

    with open(classes_path) as handle:
        class_names = [line.strip() for line in handle.readlines() if line.strip()]
    with open(anchors_path) as handle:
        anchors = [float(x) for x in handle.readline().split(",")]
    anchors = np.array(anchors).reshape(-1, 2)

    num_anchors = len(anchors)
    num_classes = len(class_names)
    is_tiny = num_anchors == 6
    try:
        yolo_model = load_model(weights, compile=False)
    except Exception:
        yolo_model = (
            tiny_yolo_body(Input(shape=(None, None, 3)), num_anchors // 2, num_classes)
            if is_tiny
            else yolo_body(Input(shape=(None, None, 3)), num_anchors // 3, num_classes)
        )
        yolo_model.load_weights(weights)

    sess = K.get_session()
    input_image_shape = K.placeholder(shape=(2,))
    boxes, scores, classes = yolo_eval(
        yolo_model.output,
        anchors,
        num_classes,
        input_image_shape,
        score_threshold=score,
        iou_threshold=iou,
    )
    return {
        "np": np,
        "K": K,
        "sess": sess,
        "model": yolo_model,
        "boxes": boxes,
        "scores": scores,
        "classes": classes,
        "class_names": class_names,
        "input_image_shape": input_image_shape,
        "image_size": image_size,
        "letterbox_image": __import__("yolo3.utils", fromlist=["letterbox_image"]).letterbox_image,
    }


def _detect(ctx, image_path):
    np = ctx["np"]
    from PIL import Image

    image = Image.open(image_path).convert("RGB")
    size = ctx["image_size"]
    boxed_image = ctx["letterbox_image"](image, (size, size))
    image_data = np.array(boxed_image, dtype="float32") / 255.0
    image_data = np.expand_dims(image_data, 0)
    out_boxes, out_scores, out_classes = ctx["sess"].run(
        [ctx["boxes"], ctx["scores"], ctx["classes"]],
        feed_dict={
            ctx["model"].input: image_data,
            ctx["input_image_shape"]: [image.size[1], image.size[0]],
            ctx["K"].learning_phase(): 0,
        },
    )
    results = []
    for i, c in reversed(list(enumerate(out_classes))):
        predicted_class = ctx["class_names"][c]
        top, left, bottom, right = out_boxes[i]
        top = max(0, int(np.floor(top + 0.5)))
        left = max(0, int(np.floor(left + 0.5)))
        bottom = min(image.size[1], int(np.floor(bottom + 0.5)))
        right = min(image.size[0], int(np.floor(right + 0.5)))
        results.append([predicted_class, left, top, right, bottom])
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--yolo-root", required=True)
    parser.add_argument("--weights", default=None)
    parser.add_argument("--classes", default=None)
    parser.add_argument("--anchors", default=None)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--score", type=float, default=0.3)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--image-size", type=int, default=416)
    args = parser.parse_args()

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", args.gpu)
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

    weights = args.weights or os.path.join(args.yolo_root, "trained_weights_stage_1.h5")
    classes_path = args.classes or os.path.join(args.yolo_root, "model_data", "voc_classes.txt")
    anchors_path = args.anchors or os.path.join(args.yolo_root, "model_data", "yolo_anchors.txt")

    ctx = _build_yolo(args.yolo_root, weights, classes_path, anchors_path, args.score, args.iou, args.image_size)

    out = sys.stdout
    out.write(json.dumps({"ready": True}) + "\n")
    out.flush()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
        except ValueError:
            continue
        request_id = request.get("id")
        try:
            boxes = _detect(ctx, request["image"])
            response = {"id": request_id, "boxes": boxes}
        except Exception as exc:  # noqa: BLE001 - 桥接进程不能因单张图片失败退出
            response = {"id": request_id, "error": str(exc)}
        out.write(json.dumps(response) + "\n")
        out.flush()


if __name__ == "__main__":
    main()
