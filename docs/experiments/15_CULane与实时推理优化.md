# Polar R-CNN CULane 与实时推理优化

联合入口已默认切换到 Polar R-CNN DLA34 CULane。普通配置使用 PyTorch FP32。要在已验证的 CUDA 主机上保留逐帧结果，优先试 `--lane-cuda-graph`。若接受少量目标检测和轨迹变化，可叠加本机构建的 TensorRT FP16 检测引擎。

## 测试范围

- 使用[上一轮](14_国内道路实时感知与叠加.md)的 23 条国内道路片段，每轮 2,814 帧。7 段济青高速为原生 29.97 或 30 Hz，每段取前 180 帧。8 段城市实拍为 5 Hz，另外 8 段 VIL-100 独立道路为 10 Hz。覆盖昼夜、车流稀疏与密集、直道与弯道、雨天、逆光、雾、过桥和隧道。尚缺原生 30 Hz 的国内城市夜间和密集车流片段。
- i5-14400F，16 GB 共享 NVIDIA GPU，CUDA 12.8，PyTorch 2.8.0，Ultralytics 8.3.184。Linux 部署。720p 输入，YOLO11s BDD100K 输入宽 960，M1 持续低照增强，BoT-SORT 含背景运动补偿。未改变检测和轨迹确认阈值。
- 每个片段前 10 帧预热，统计 2,584 帧。用独立到达时钟送入 30 Hz，保留原始视频时间戳。每帧处理完并写日志后才能请求下一帧。无预取、跳帧、插帧和跨帧批处理。
- 预算 33.33 ms。从计划到达到当帧 720p 叠加图完成，包含排队、解码、感知、日志对象整理与绘制。写盘会影响下一帧排队。未包含显示器刷新、传感器采集、视频编码或网络传输。下表处理时间从开始解码计至画完，不计排队。低帧率源只能用于算力压力测试。

## 逐项试验

在夜间路口、夜间直道、城市车流、夜市、雨天五段上，每种方案单轮 526 帧，476 帧计时。两段最密集片段平均每帧 59.65 和 67.06 个候选框。

| 与基线相比的改动 | 感知均值 ms | 处理均值 ms | 与基线配对的显示框 / 11,044 | 连续配对时试验轨迹 ID 变化 |
|---|---:|---:|---:|---:|
| PyTorch FP32 基线 | 20.81 | 26.54 | 11,044 | 0 |
| M2 PyTorch FP16 | 20.55 | 27.74 | 11,010 | 18 |
| M3 自动混合精度 | 21.59 | 26.92 | 11,044 | 0 |
| M2 TensorRT FP32 | 20.55 | 25.99 | 11,041 | 0 |
| M2 TensorRT FP16 | 18.56 | 23.93 | 11,033 | 2 |
| M4 减少空分组和标签投票开销 | 20.66 | 25.97 | 11,044 | 0 |
| 上一行再加 M3 FP32 CUDA Graph | 18.57 | 24.01 | 11,044 | 0 |

上述差异包含调度波动。固定同一批检测、关闭图像运动估计后单独重放 M4，后三轮每帧均值约从 2.76 ms 到 2.67 ms。只跳过既无输入也无已跟踪和丢失目标的分组，保留时钟与重新确认规则。类别未发生变化时省去计票，混合车型仍按最近五次观测加权且至少三票。

M3 保留原精度。固定尺寸的骨干网络、特征融合和候选生成使用 CUDA Graph，动态索引的 ROI 头和车道解码继续逐帧执行。M2 只替换网络前向计算，TensorRT FP16 允许部分层保留 FP32。两个 PyTorch 半精度变体仅作实验，未加入常规运行参数。

## 23 段原始回放码流

使用相同的 23 段，原码流均保持不变。C 是切换到 CULane 后的基线，G 增加 M4 优化和 M3 CUDA Graph，T 在 G 上再加 M2 TensorRT FP16。C 和 G 各一轮，T 合并最终两轮，分别为 `cu0`、`graphall`、`joint2` 和 `joint3`。两轮 T 的计时帧合计 5,168。

| 运行范围 | 处理均值 ms | 到达至叠加 P50 ms | P95 ms | P99 ms | 33.33 ms 内 |
|---|---:|---:|---:|---:|---:|
| C 全部 | 25.21 | 23.78 | 47.10 | 569.63 | 93.03% |
| G 全部 | 23.97 | 22.92 | 50.91 | 458.82 | 93.54% |
| T 全部 | 22.13 | 20.98 | 40.75 | 391.71 | 94.35% |
| T 可硬解的 22 段 | 21.60 | 20.94 | 26.46 | 56.74 | 97.13% |
| T 济青高速 7 段 | 21.05 | 20.45 | 27.42 | 61.23 | 95.80% |
| T 城市 8 段合计 | 24.20 | 22.45 | 366.11 | 531.33 | 87.24% |
| T 城市硬解 7 段 | 22.23 | 22.21 | 26.91 | 55.88 | 98.00% |
| T 林荫路口 CPU | 40.19 | 357.50 | 548.85 | 578.91 | 0.00% |
| T VIL-100 8 段 | 21.98 | 21.57 | 25.35 | 43.83 | 98.61% |

全样本平均处理时间下降约 12.2%。首次初始化在 T 中最大约 1.53 秒，未计入热帧。城市密集车流 dj13708、夜市 dj14948 的平均处理时间分别由 27.16、28.54 ms 降至 23.37、24.07 ms。夜间灯控路口 dj12304 从 25.72 ms 降至 22.00 ms。

**尚不能保证稳定 30 Hz。** 高速 C 的单轮按时率为 98.57%，T 的两轮分别为 92.69% 和 98.91%。山间高速 jq305 的 170 个热帧中，实际处理超过预算的数量分别为 19 和 1，个别慢帧还会导致排队。高速最长连续超时 22 帧。两轮间既有解码也有感知耗时波动，当前证据无法定位到单一算子。测试使用共享主机，部分轮次与其他检查重叠，单轮差异不宜归因于某一代码改动。

最早的 T 试验 `joint1` 在首次推理时额外加载了一次检测引擎，之后改为首次推理完成再读取类别表。该轮单独统计，整体按时率 94.93%，城市硬解按时率只有 93.33%。将其与最终两轮一并列入敏感性检查时，7,752 个热帧按时率为 94.54%，P95 为 38.98 ms。

### 单独实验，改变 4:4:4 输入编码

林荫路口 dj15428 的 H.264 4:4:4 原片需要 CPU 解码。在 T 的两轮中，平均每帧解码 22.46 ms，感知 15.16 ms，绘制 2.24 ms。每帧处理本身已超过预算，队列持续增长。若可以控制相机编码器或离线回放输入，可将一幅图分为 8 个切片，利用同帧解码线程。离线生成一次无损副本，保留 4:4:4、原时间戳和每个 RGB 像素。每个包当次返回一幅图，84 帧均完成逐像素哈希核验，三个独立回放与原片的感知输出一致。

文件从 22.28 MB 增加到 66.70 MB。三轮 222 个热帧解码均值 5.62 ms，处理均值 24.74 ms，P95 延迟 56.09 ms，按时率 88.29%。这是对可控输入编码的实验，未替换主表中的原片成绩。离线转码耗时未计入在线路径。对外部给定的固定码流，仍须承担原来的解码成本。

```bash
python scripts/prepare_china_replay.py --sliced-output data/processed/cn-sliced
python scripts/run_pipeline.py --common data/processed/cn-sliced/common.yaml --sample-id dj15428 \
    --parallel --overlay --decoder nvdec --lane-cuda-graph --pace-fps 30 --no-video \
    --detection-config checkpoints/experiment/fp16/detector.yaml --output outputs/slice-test
```

## 结果一致性

用每段的全部帧核验 I3 版本、I5/I6 对齐、车道观测和 I7 掩码。M4 优化与 M3 CUDA Graph 一起启用时，2,814 帧相对于 CULane 基线的感知记录一致，比较时忽略输出目录和计时。八段独立道路的车道带宽 F1 为 **50.52%**，可见行匹配 F1 为 **94.00%**。前者要求 20 像素标线带 IoU 至少为 0.5，后者要求至少一半标注行的横向偏差不超过 16 像素。二者衡量的内容不同。上一轮 LLAMAS 分别为 49.00% 与 84.90%。CULane 在逆光排队路段仍有明显横跳。

增加 TensorRT FP16 后，在同类别、IoU ≥ 0.5 条件下逐帧一对一配对。基线 26,281 个显示框中配对 26,251 个，试验共输出 26,299 个。18,885 个基线已确认轨迹观测中配对 18,755 个，17,583 组连续匹配中有 2 次试验 ID 改变。两侧都明确颜色的 940 个灯轨迹观测无颜色冲突，试验比基线多 1 个有色观测。车道状态与告警变化均为 0 帧，两个车道 F1 保持不变。目标配对反映与原模型的一致性，不能推断检测、跟踪或灯色准确率。

## 复现

先按 [README](../../README.md) 准备数据和模型。以下示例使用独立依赖目录，只在部署 GPU 上构建本机引擎。构建器先核验原始权重，输出目录须为新目录。运行时检查引擎 SHA-256、版本、输入尺寸和配置。引擎以 [NVIDIA TensorRT Python API](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/python-api-docs.html) 构建，禁止将引擎和模型文件加入 Git。

```bash
python -m pip install --no-deps --target .venv/trt -r requirements-tensorrt.txt
export PYTHONPATH="src:.venv/trt"
python scripts/build_yolo_engine.py --precision fp16 --output checkpoints/experiment/fp16

run_roads() {
    name="$1"
    shift
    for dataset in cn-roads vil-causal
    do
        python scripts/run_pipeline.py --common "data/processed/$dataset/common.yaml" \
            --all --max-frames 180 --parallel --overlay --decoder nvdec \
            --pace-fps 30 --no-video --output "outputs/$name" "$@" || return 1
        python scripts/check_perception.py --manifest "data/processed/$dataset/manifest.yaml" \
            --output "outputs/$name" || return 1
    done
    python scripts/summarize_realtime.py --by-source "outputs/$name"
    python scripts/evaluate_vil_replay.py "outputs/$name"
}
run_roads culane
run_roads graph --lane-cuda-graph
run_roads joint --lane-cuda-graph --detection-config checkpoints/experiment/fp16/detector.yaml
python scripts/compare_perception.py outputs/culane outputs/joint
```

当前代码默认含 M4 优化。上述第一组用于复查推理方案差异。历史原始基线只包含模型切换，M4 的独立收益见五段试验。
