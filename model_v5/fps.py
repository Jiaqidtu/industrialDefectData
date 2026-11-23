"""在同一块 GPU 上按同一协议测所有模型的吞吐，供论文效率表使用。

    python -m model_v5.fps --json runs/fps_all.json

## 为什么必须重测

训练时记录的 `efficiency.FPS` 是各 run 在**各自的执行主机**上测的：教师
`fp_tiny` 跑在 gpua100 的 n-62-18-8，学生 `f_kd` 跑在 gpul40s 的 n-62-13-15。
"学生比教师快 1.5 倍"因此是两块不同的卡在比，不是两个模型在比。参照基线
（YOLOv8n/s、RT-DETR-l）此前根本没有 FPS。

## 协议（与 model/yolo_sam2.py:benchmark_fps 一致）

640 px，batch 1，**纯前向、不含 NMS**，5 次预热 + 30 次计时，
`torch.cuda.synchronize()` 前后各一次。batch 1 是 train.py 记录时的实际取值
（`efficiency_report` 的默认参数），这里保持一致，并额外报 batch 8。
"""
import argparse
import json
import time

import torch


def bench(forward, device, imgsz=640, batch=1, warmup=5, iters=30):
    x = torch.zeros(batch, 3, imgsz, imgsz, device=device)
    with torch.no_grad():
        for _ in range(warmup):
            forward(x)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            forward(x)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
    return round(batch * iters / dt, 2)


def main():
    ap = argparse.ArgumentParser("统一 GPU 上的吞吐基准")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batches", nargs="+", type=int, default=[1, 8])
    ap.add_argument("--json", default="runs/fps_all.json")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    print(f"GPU: {torch.cuda.get_device_name(0) if a.device.startswith('cuda') else 'cpu'}")
    print(f"协议: {a.imgsz} px, 纯前向不含 NMS, 5 预热 + 30 计时\n")

    # (名字, 类型, 权重路径)
    targets = [
        ("teacher",      "ours",  "runs/fp_tiny_s0/best.pt"),
        ("student_ctl",  "ours",  "runs/f_ctl_s0/best.pt"),
        ("student_kd",   "ours",  "runs/f_kd_s0/best.pt"),
        ("yolov8n",      "ultra", "runs/f3_v8n_s0/weights/best.pt"),
        ("yolov8s",      "ultra", "runs/f3_v8s_s0/weights/best.pt"),
        ("rtdetr_l",     "ultra", "runs/f3_rtdetr32_s0/weights/best.pt"),
        ("yolov8s_paper","ultra", "runs/cal_v8s_300/weights/best.pt"),
    ]

    out = {"gpu": torch.cuda.get_device_name(0) if a.device.startswith("cuda") else "cpu",
           "imgsz": a.imgsz, "protocol": "forward only, no NMS, warmup 5, iters 30",
           "models": {}}

    for name, kind, path in targets:
        try:
            if kind == "ours":
                from model.yolo_sam2 import YOLOSAM2
                m = YOLOSAM2.load(path, map_location="cpu").to(a.device).eval()
                fwd = m
                params = m.param_counts()["total_M"]
                gflops = m.flops(a.imgsz)
            else:
                from ultralytics import YOLO, RTDETR
                cls = RTDETR if "rtdetr" in name else YOLO
                m = cls(path)
                m.model.to(a.device).eval()
                fwd = m.model
                params = sum(p.numel() for p in m.model.parameters()) / 1e6
                gflops = None       # ultralytics 的 info() 另报，不在此处混用
            row = {"params_M": round(params, 3), "GFLOPs": gflops}
            for b in a.batches:
                row[f"FPS_b{b}"] = bench(fwd, a.device, a.imgsz, b)
            out["models"][name] = row
            print(f"{name:<15} {params:>7.2f} M  " +
                  "  ".join(f"b{b}={row[f'FPS_b{b}']:>7.1f}" for b in a.batches))
            del m
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"{name:<15} 跳过：{type(e).__name__}: {e}")
            out["models"][name] = {"error": f"{type(e).__name__}: {e}"}

    json.dump(out, open(a.json, "w"), indent=2)
    print(f"\n写入 {a.json}")
    print("注意：论文的效率表必须只用本文件的数字，训练日志里的 FPS 来自不同主机。")


if __name__ == "__main__":
    main()
