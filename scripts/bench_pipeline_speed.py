# -*- coding: utf-8 -*-
"""两阶段推理链路的耗时基准：按「每帧」归一，拆开阶段1、跟踪、逐头阶段2、绘制与编码。

用途：定位「帧率上不去」的瓶颈在哪一段，并对比逐头单张 predict / 整批 predict、
不同 stage2 imgsz、fp16、直接调 nn.Module 的差异。只读权重与样例视频，不改业务代码。

用法（在 smoke-monitor-web 根目录）：
    python scripts/bench_pipeline_speed.py
    python scripts/bench_pipeline_speed.py --stage2 models/stage2/smoke_cig_s640_e100_best.pt --imgsz 640 --stage1-imgsz 640
"""
from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from webapp.services.infer_engine import (  # noqa: E402
    InferEngine,
    InferParams,
    _draw_detections,
    _draw_hud,
    new_vote_state,
)
from webapp.services.face_detector import new_face_tracker  # noqa: E402


def make_tracker(gmc_method="sparseOptFlow", downscale: int = 2):
    """构造不同 GMC 配置的 BoT-SORT（None=关光流补偿，downscale 越大越省）。"""
    from ultralytics.trackers.bot_sort import BOTSORT
    from ultralytics.utils import ROOT as ULTRALYTICS_ROOT
    from ultralytics.utils import IterableSimpleNamespace, yaml_load

    config = yaml_load(ULTRALYTICS_ROOT / "cfg/trackers/botsort.yaml")
    config["gmc_method"] = gmc_method
    tracker = BOTSORT(args=IterableSimpleNamespace(**config), frame_rate=30)
    tracker.gmc.downscale = downscale
    return tracker


def bench_frames(fn, n_frames: int, warmup: int = 1, runs: int = 3) -> float:
    """跑 fn（内部处理 n_frames 帧），返回每帧平均毫秒（含框架开销，CUDA 同步后计时）。"""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(runs):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / runs / n_frames * 1000.0


def bench_call(fn, warmup: int = 3, runs: int = 10) -> float:
    """单次调用平均毫秒。"""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(runs):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / runs * 1000.0


def read_frames(video: Path, count: int) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise SystemExit(f"无法打开视频: {video}")
    frames = []
    while len(frames) < count:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    capture.release()
    return frames


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", default=str(ROOT / "samples" / "smoke_test.mp4"))
    parser.add_argument("--frames", type=int, default=15)
    parser.add_argument("--stage1", default=str(ROOT / "models/stage1/head/head_crowdhuman_best.pt"))
    parser.add_argument("--stage2", default=str(ROOT / "models/stage2/smoke_cig_s640_e100_best.pt"))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--stage1-imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--roi", type=float, default=0.2, help="四边统一 ROI 比例（可负）")
    parser.add_argument("--roi-top", type=float)
    parser.add_argument("--roi-bottom", type=float)
    parser.add_argument("--roi-left", type=float)
    parser.add_argument("--roi-right", type=float)
    args = parser.parse_args()

    def roi_value(value):
        return args.roi if value is None else value

    frames = read_frames(Path(args.video), args.frames + 2)
    probe = frames[0]
    n = len(frames) - 1
    work = frames[1:]
    print(f"video={Path(args.video).name} size={probe.shape[1]}x{probe.shape[0]} frames_used={n}")

    params = InferParams(
        weights_path=args.stage2,
        device="cuda:0",
        imgsz=args.imgsz,
        stage1_imgsz=args.stage1_imgsz,
        detector_kind="head",
        head_weights_path=args.stage1,
        head_conf=args.conf,
        conf=args.conf,
        iou=0.70,
        roi_top=roi_value(args.roi_top), roi_bottom=roi_value(args.roi_bottom),
        roi_left=roi_value(args.roi_left), roi_right=roi_value(args.roi_right),
    )
    engine = InferEngine(params)
    print(f"stage1={engine.face_model_name} imgsz={args.stage1_imgsz} | "
          f"stage2={engine.model_name} imgsz={args.imgsz}")

    # ---------- 阶段1：整帧头部检测 ----------
    for sz in (args.stage1_imgsz, 640):
        object.__setattr__(engine.face_detector, "imgsz", sz)
        t = bench_frames(lambda: [engine.face_detector.predict(f) for f in work], n, warmup=1, runs=3)
        print(f"[stage1] head predict imgsz={sz}: {t:.1f} ms/frame")
    object.__setattr__(engine.face_detector, "imgsz", args.stage1_imgsz)

    tracker = new_face_tracker()
    regions_per_frame = [engine.face_detector.detect(f, tracker, params.roi_ratio) for f in work]
    counts = [len(r) for r in regions_per_frame]
    print(f"[stage1] heads/frame mean={np.mean(counts):.2f} min={min(counts)} max={max(counts)}")

    # 跟踪单独计时：BoT-SORT 的 GMC（sparseOptFlow 全局运动补偿）各档代价
    boxes_per_frame = [engine.face_detector.predict(f) for f in work]
    for method, down in (("sparseOptFlow", 2), ("sparseOptFlow", 4), ("sparseOptFlow", 8), (None, 2)):
        def track_all(method=method, down=down):
            local = make_tracker(method, down)
            for f, b in zip(work, boxes_per_frame):
                if b is not None and len(b):
                    local.update(b.cpu().numpy(), f)
        t = bench_frames(track_all, n, warmup=1, runs=3)
        print(f"[stage1] BoT-SORT gmc={method} downscale={down}: {t:.1f} ms/frame")

    def detect_all():
        local = new_face_tracker()
        for f in work:
            engine.face_detector.detect(f, local, params.roi_ratio)
    t_stage1_full = bench_frames(detect_all, n, warmup=1, runs=2)
    print(f"[stage1] detect(predict+tracker, gmc 默认): {t_stage1_full:.1f} ms/frame")

    # ---------- 阶段2：按 ROI 裁剪 ----------
    crops_per_frame = []
    for frame, regions in zip(work, regions_per_frame):
        crops_per_frame.append([frame[t:b, l:r].copy() for (l, t, r, b) in (x.crop for x in regions)])
    all_crops = [c for crops in crops_per_frame for c in crops]
    if all_crops:
        hw = [(c.shape[1], c.shape[0]) for c in all_crops]
        print(f"[crop] n={len(all_crops)} w x h mean={np.mean([w for w, _ in hw]):.0f}x"
              f"{np.mean([h for _, h in hw]):.0f} max={max(w for w, _ in hw)}x{max(h for _, h in hw)}")

    def loop_stage2(imgsz: int):
        for crops in crops_per_frame:
            for crop in crops:
                engine.model.predict(crop, imgsz=imgsz, conf=params.conf, iou=params.iou,
                                     device=params.device, verbose=False)

    def batch_stage2(imgsz: int):
        for crops in crops_per_frame:
            if crops:
                engine.model.predict(crops, imgsz=imgsz, conf=params.conf, iou=params.iou,
                                     device=params.device, verbose=False)

    if all_crops:
        for sz in (args.imgsz, 640, 480, 320):
            t = bench_frames(lambda: loop_stage2(sz), n, warmup=1, runs=3)
            print(f"[stage2] per-head loop imgsz={sz}: {t:.1f} ms/frame "
                  f"({t / max(np.mean(counts), 1e-6):.1f} ms/head)")
        for sz in (args.imgsz, 640, 480, 320):
            t = bench_frames(lambda: batch_stage2(sz), n, warmup=1, runs=3)
            print(f"[stage2] batched     imgsz={sz}: {t:.1f} ms/frame")

    # 固定批量（同一张 crop 复制）：看框架每次调用的固定开销
    if all_crops:
        base = all_crops[0]
        for batch in (1, 2, 4, 6):
            crops = [base] * batch
            t = bench_call(lambda: engine.model.predict(crops, imgsz=args.imgsz, conf=params.conf,
                                                        iou=params.iou, device=params.device, verbose=False),
                           warmup=2, runs=6)
            print(f"[batch] b={batch} imgsz={args.imgsz}: {t:.1f} ms/call ({t / batch:.1f} ms/img)")

    # 纯 nn.Module 前向（跳过 ultralytics 每次调用的 predictor 创建与 warmup）
    net = engine.model.model.eval()
    for sz in (args.imgsz, 640, 480, 320):
        x = torch.zeros(1, 3, sz, sz, device="cuda")
        print(f"[raw] nn.Module 1x3x{sz}x{sz} fp32: {bench_call(lambda: net(x)):.2f} ms")
    half_net = copy.deepcopy(net).half()
    for sz in (args.imgsz, 640):
        x = torch.zeros(1, 3, sz, sz, device="cuda", dtype=torch.float16)
        print(f"[raw] nn.Module 1x3x{sz}x{sz} fp16: {bench_call(lambda: half_net(x)):.2f} ms")
    if all_crops:
        b = min(4, len(all_crops))
        x = torch.zeros(b, 3, 640, 640, device="cuda")
        print(f"[raw] nn.Module {b}x3x640x640 fp32: {bench_call(lambda: net(x)):.2f} ms")

    # ---------- 绘制与编码 ----------
    frame = work[0]
    state = new_vote_state(params)
    faces = regions_per_frame[0]
    boxes = engine._detect_cigarettes(frame.copy(), faces) if faces else []
    votes = [(0, False, True)] * len(faces)
    t_draw = bench_call(lambda: _draw_detections(frame.copy(), faces, boxes, votes, state))
    t_hud = bench_call(lambda: _draw_hud(frame.copy(), 1, len(faces), len(boxes), 12.3, 0))
    t_jpg = bench_call(lambda: cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85]))
    small = cv2.resize(frame, (960, int(960 * frame.shape[0] / frame.shape[1])))
    t_jpg_small = bench_call(lambda: cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), 85]))
    print(f"[post] draw={t_draw:.2f} ms, hud={t_hud:.2f} ms, jpeg1280={t_jpg:.2f} ms, "
          f"jpeg960={t_jpg_small:.2f} ms")

    # ---------- 端到端 ----------
    vote_state = new_vote_state(params)
    t_e2e = bench_frames(lambda: [engine.process_frame(f, vote_state) for f in work], n, warmup=0, runs=2)
    print(f"[e2e] 现状 process_frame: {t_e2e:.1f} ms/frame -> {1000.0 / t_e2e:.1f} FPS")

    # 模拟优化版：stage1@640 + 整批 stage2@640 + 绘制 + 编码，分别测 GMC 默认/关闭
    def optimized(gmc_method, gmc_down):
        tracker = make_tracker(gmc_method, gmc_down)
        for f in work:
            faces = engine.face_detector.detect(f, tracker, params.roi_ratio)
            marked = f.copy()
            crops = [marked[t:b, l:r].copy() for (l, t, r, b) in (x.crop for x in faces)]
            if crops:
                engine.model.predict(crops, imgsz=640, conf=params.conf, iou=params.iou,
                                     device=params.device, verbose=False)
            cv2.imencode(".jpg", marked, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    object.__setattr__(engine.face_detector, "imgsz", 640)
    for method, down, label in (("sparseOptFlow", 2, "gmc 默认"), ("sparseOptFlow", 8, "gmc=8"),
                                (None, 2, "gmc 关")):
        t_opt = bench_frames(lambda m=method, d=down: optimized(m, d), n, warmup=0, runs=2)
        print(f"[sim] stage1@640 + batch@640 + jpeg ({label}): {t_opt:.1f} ms/frame -> {1000.0 / t_opt:.1f} FPS")

    capture = cv2.VideoCapture(str(args.video))
    print(f"[io] capture.read: {bench_call(capture.read, warmup=3, runs=20):.2f} ms")
    capture.release()


if __name__ == "__main__":
    main()

