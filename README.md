# 2DUPS · 单目 RGB 道路视频的 2D 感知原型

项目目标是把单目 RGB 道路视频整理为可复用的 2D 感知链路：数据接入、图像预处理、目标检测、语义/车道分割、多目标跟踪、系统集成，以及独立评测层。系统不输出真实距离、深度、TTC、碰撞风险、规划或控制结论。

![主架构图](docs/figures/图1-1_全新设计_2D感知系统架构.svg)

当前实现状态：

- M0：支持 BDD100K 视频、VIL-100 的 10 Hz 回放和 KITTI Road 单图。KITTI 当前只通过合成数据测试。
- M1：联合视频按持续曝光变化切换暗部提亮和近白高光压缩。独立图像实验保留完整质量评价、去噪及 CLAHE。
- M2：支持 YOLO11 系列逐帧检测和交通灯颜色提取，已在五段 BDD100K 视频中接入 M4。
- M3 支持作业 4 的 OpenCV、Polar R-CNN DLA34 车道线方案。作业 5 采用 TwinLiteNet+ 共享一次前向推理，输出车道线和可行驶区域两张 I7 掩码。
- M4：已接入 Ultralytics BoT-SORT 稳定配置及 ByteTrack 基线，输出 I6；支持背景运动补偿、车辆细类稳定与丢失恢复，尚未进行正式跟踪评测。
- M5、E：接口和配置骨架已建立，算法和指标实现待补齐。

## 开始开发

每位成员在自己的 Linux x86_64 服务器上独立 clone 仓库、创建项目专用环境、取得数据和权重。仓库内不写服务器绝对路径，也不依赖其他成员的服务器或 Conda 环境。

```bash
git clone https://github.com/saturn756/2DUPS.git
cd 2DUPS
conda env create -f environment.yml
conda activate 2dups
python -m pip install -r requirements-lock-linux-py311.txt
python -m pip install --no-deps -e .
python -m pip check
python -m pytest -q
```

获取五段 BDD100K 视频和对应 JSON 的命令见[样本说明](docs/datasets/08_BDD100K_五段小样本.md)。数据放在 `data/raw/bdd100k/`，不进入 Git；取得后先校验：

```bash
sha256sum -c configs/datasets/bdd100k-five.sha256
python scripts/run_dataloader.py --sample-id 359ce11c-e2f58b33 --max-frames 30
python scripts/run_m1_preprocess.py --sample-id 359ce11c-e2f58b33 --max-frames 20
```

完整的五段数据接入检查：

```bash
python scripts/run_dataloader.py
python scripts/run_m1_preprocess.py --max-frames 320 --stride 100
```

## M0 → M1 → M2 检测冒烟链路

M2 配置固定了官方 YOLO11n 权重的仓库相对路径和 SHA-256。权重不提交 Git；每台服务器按[协作规范](docs/team/01_协作开发与复现规范.md)分别取得并核对。

```bash
python scripts/run_m2_detection.py --sample-id 359ce11c-e2f58b33 --max-frames 3
python scripts/run_m2_detection.py --sample-id 359ce11c-e2f58b33 --start-frame 302 --max-frames 1 --json
```

第二条命令输出 I5 JSON，用于检查真实检测框和接口对齐，不计算准确率。`python scripts/run_pipeline.py --module-config configs/m2_detection.yaml --dry-run` 只解析配置。

## M0 至 M4 联合运行与信号灯识别

准备项目 Linux 环境、清单中的五段 BDD100K 数据和 YOLO11s 专用权重。中文视频在 Linux 上使用系统的 Noto Sans CJK 与 DejaVu Sans Mono 字体（Ubuntu 软件包 fonts-noto-cjk、fonts-dejavu-core）。以下命令下载并校验 Polar R-CNN CULane 车道权重，运行夜间路口并检查输出。

```bash
python scripts/setup_lane_model.py --dataset culane
python scripts/run_pipeline.py --sample-id 793b6756-ef820bf7 --output outputs/junction
python scripts/check_perception.py --sample-id 793b6756-ef820bf7 --output outputs/junction
```

运行全部样本时，使用新的输出目录。推理与视频渲染可以分开执行。

```bash
python scripts/run_pipeline.py --all --output outputs/perception --no-video
python scripts/run_pipeline.py --all --output outputs/perception --render-only
python scripts/check_perception.py --output outputs/perception
```

- 每个样本目录包含 perception.mp4、frames.jsonl、summary.json、实际配置与 I7 掩码。帧日志的 `m1` 包含原始曝光、处理版本、原因与耗时。渲染按日志重建实际输入像素，不重复推理。日志保留完整候选，视频只画带有当前图像证据的车道线。
- M1 默认 `--m1-policy lowlight_gamma`。持续变暗达 2 倍且满足低照条件 2 秒后，暗部按 γ=0.90 提亮，近白高光最多压低 24 级。持续回亮 2 秒后关闭。两次切换至少间隔 5 秒。切换时重新建立车道与跟踪状态，ID 可能变化。用 `--m1-policy raw` 做原图对照，或把 [配置](configs/m1_preprocess.yaml) 的 `video_lowlight.glare_strength` 设为 0 只提亮。
- M2 使用 YOLO11s 及 960 输入。0.10 以上低分候选供 M4 续接，M3 辅助车辆框及独立检测显示按 0.25 筛选。M3 默认使用 Polar R-CNN DLA34 CULane。加 `--lane-config configs/m3_segmentation_llamas.yaml` 可回测 LLAMAS。M4 使用 BoT-SORT。M5 不参与。
- I5 中的 signal 是当前灯色候选，I6 中的 signal 是各 ID 的确认结果。上方数字表示当帧已确认轨迹的灯色分布。白色角框为候选，青框为普通目标轨迹，红、黄、绿框为已确认的灯色，灰框为待定。标志牌只显示通用类别。画面只标类别或已确认的灯色，小目标可只画框。跟踪编号保留在 I6 日志中，供跨帧关联和显示平滑使用。结果不指定哪一盏灯适用于自车。
- [联调记录与限制](docs/experiments/12_M0至M4信号灯联调.md)含真实片段、诊断口径与失败情况。

### 国内道路回放和性能测试

按 VIL-100 许可准备 `data/raw/assignment-4/VIL100/JPEGImages`，在新目录生成 10 段回放。每段保留 100 帧。输出视频附原始序列和 CC BY-NC-SA 4.0 署名。

```bash
python scripts/prepare_vil100_replay.py
python scripts/run_pipeline.py --all --common data/processed/vil100-cn/common.yaml --parallel --overlay --pace-fps 30 --no-video --output outputs/road960
python scripts/check_perception.py --manifest data/processed/vil100-cn/manifest.yaml --output outputs/road960
python scripts/run_pipeline.py --all --common data/processed/vil100-cn/common.yaml --render-only --output outputs/road960
```

`--parallel` 只并行处理当前帧。M4 光流和 M2 同时开始，关联和 M3 等待当帧检测框。`--overlay` 使用当前 RGB 直接叠加，`--no-video` 关闭离线编码。设置 `--pace-fps 30` 后按固定时钟模拟到帧，前 10 帧单独预热，排队和绘制都计入延迟。没有预取或跳帧。普通 `--profile` 不限速，未开叠加时终点为帧日志写入。默认命令保留离线视频输出。

[国内道路实时实验](docs/experiments/14_国内道路实时感知与叠加.md)记录了济青高速、北京、深圳及 VIL-100 独立路段的片段来源、复现步骤和超时情况。独立路段用以下命令复测，输出目录须为空或尚未创建。下面的硬解命令需要 CUDA 设备 0 和支持 NVDEC 的 PyAV。默认解码器是 CPU，可省去 `--decoder nvdec`，其余参数保持不变。硬解需要无 B 帧的 H.264，4:4:4 等不支持的像素格式在首帧前改走 CPU 并记录。按实际解码器分组，不能把 5 Hz 或 10 Hz 的回放当作原生 30 Hz 录像。

```bash
python scripts/prepare_vil100_replay.py --holdout --output data/processed/vil-causal
python scripts/prepare_china_replay.py
python scripts/check_replay_decoders.py data/processed/cn-roads/manifest.yaml data/processed/vil-causal/manifest.yaml
python scripts/run_pipeline.py --all --common data/processed/cn-roads/common.yaml --max-frames 180 --parallel --overlay --pace-fps 30 --no-video --decoder nvdec --output outputs/domestic-live
python scripts/run_pipeline.py --all --common data/processed/vil-causal/common.yaml --parallel --overlay --pace-fps 30 --no-video --decoder nvdec --output outputs/domestic-live
python scripts/summarize_realtime.py outputs/domestic-live
python scripts/summarize_realtime.py --by-source outputs/domestic-live
python scripts/evaluate_vil_replay.py outputs/domestic-live
```

### CULane 实时推理

联合入口默认使用 CULane。上面的两条 `run_pipeline.py` 命令可以同时追加 `--lane-cuda-graph`，以 FP32 重放当前帧的固定形状计算。M4 自动跳过没有输入和待维护轨迹的空分组，仍推进帧号。原生 30 Hz 高速、城市低帧率压力测试、逐帧对照和可选 TensorRT FP16 的复现命令见[实时推理实测](docs/experiments/15_CULane与实时推理优化.md)。

若回放源可控，运行 `python scripts/prepare_china_replay.py --sliced-output data/processed/cn-sliced` 可在独立目录生成 4:4:4 林荫路口的无损多切片副本和清单。该操作会核对每帧 RGB 与时间戳，其他路段仍引用原文件。原始码流的成绩需单独保留。

## 作业 5 场景理解

**H 层最终运行**使用 `--twin large --road-guard`，另加 `--unstructured` 处理已知的非结构化路段。先运行 `python scripts/setup_assignment_5_twin.py` 和 `python scripts/prepare_assignment_5_guard.py`，在项目环境中补充 `safetensors==0.5.3`。[最终结果](docs/experiments/17_作业5联合验收.md)及[运行手册](docs/methods/17_作业5运行手册.md)说明验证范围与局限。

### 不含 D40 分支的方案 A 对照

准备好五段 BDD100K 视频和 YOLO11s-BDD100K 权重后，在项目环境内运行以下命令。视频输入须为 1280 × 720。选择新输出目录。

```bash
python scripts/setup_assignment_5_twin.py
python scripts/run_pipeline.py --twin large --sample-id 793b6756-ef820bf7 --max-frames 120 --parallel --overlay --output outputs/hw5-demo
python scripts/check_perception.py --sample-id 793b6756-ef820bf7 --output outputs/hw5-demo
```

作业 5 的 `--road-config configs/assignment_5.yaml` 默认选择 Large，`--twin medium` 更快。省去道路选项时保留作业 4 默认的 Polar R-CNN。M2 继续识别多类目标和灯色，M4 继续跟踪。青色表示本帧候选可行驶区域，绿线表示实测车道标线，跟踪编号只写入日志。坑洞实验头默认关闭，画面不能作为通行保证。

[设计与运行手册](docs/methods/16_作业5方案A设计与运行.md)包括国内道路、CPU、GPU 性能测试和对照训练命令。[实验报告](docs/experiments/16_作业5场景理解实验报告.md)包括留出集、国内连续帧实测、失效案例与视频索引。

## 作业 4 车道线提取与保持

[H 层交付清单](docs/methods/15_作业4_H层交付清单.md) · [运行说明](docs/methods/13_作业4_H层实现与运行说明.md) · [VIL-100 实验报告](docs/methods/14_作业4_实验与结果.md)

## M0 → M1 → M2 → M3 车道线集成运行

在 Linux 项目环境、五段 BDD100K 数据和 BDD100K YOLO11s 权重齐备后，在仓库根目录运行：

```bash
python scripts/setup_lane_model.py
python scripts/run_m3_bdd100k.py --device cuda:0
```

默认完整处理 manifest 中的五段视频。运行器将 M1 的默认版本固定为 `raw`，并把同一 I3 及 M2 的 I5 传给 M3；Polar R-CNN 使用 CULane 原始图像训练。每段输出 `lane_overlay.mp4`、I5/I7 JSONL、车道观测和汇总；原始视频、权重和结果均不进 Git。五段视频只有稀疏目标标注，运行结果用于链路检查，不代表正式检测/车道线精度或 M0→M5 全集成。

[BDD100K 集成记录](docs/experiments/11_M3_BDD100K集成运行.md)列出了 CULane 和 LLAMAS 两套权重的复现命令与逐视频状态统计。

## 检测与稳定跟踪

```bash
python scripts/run_m4_tracking.py --sample-id 359ce11c-e2f58b33 --max-frames 300 --output outputs/tracking/coco-demo
python scripts/run_m4_tracking.py --sample-id 359ce11c-e2f58b33 --detection-config configs/m2_detection_bdd100k.yaml --max-frames 300 --output outputs/tracking/bdd-demo
```

输出目录必须是仓库内的新目录，包含 `tracking.mp4`、I5/I6 JSONL、`motion.jsonl` 和有效配置。默认使用 `configs/m4_tracking_stable.yaml`：BoT-SORT（无需 ReID 权重）、背景光流运动补偿，车辆 car/truck/bus 共用关联组，最近 5 次观测进行分数加权类别投票（至少 3 票才切换）。使用锁定的 Ultralytics 8.3.184 与 `lap==0.5.12`，无新增依赖。跟踪入口保留 0.10 以上的检测用于低分恢复，新建轨迹阈值为 0.25，丢失缓冲为 45 帧；最近 5 个输出帧中至少 3 次高分匹配后确认 ID，候选框灰色显示。视频框使用 alpha=0.65 的因果平滑，I5/I6 框不被显示层修改。原有检测入口及 M0/M1 不变。

使用 `--tracking-config configs/m4_tracking.yaml` 可运行原 ByteTrack 基线（逐类关联、新建阈值 0.25、无运动补偿或显示平滑）。

BDD100K 微调权重按 `configs/m2_detection_bdd100k.yaml` 的路径与哈希单独取得：

```bash
mkdir -p checkpoints/m2_detection/yolo11n-bdd100k/v1
curl -fL https://huggingface.co/dronefreak/bdd100k-yolo11n/resolve/2b5554133522f96f50ce87a4df0a2de556e4b7ad/best.pt -o checkpoints/m2_detection/yolo11n-bdd100k/v1/best.pt
sha256sum checkpoints/m2_detection/yolo11n-bdd100k/v1/best.pt
```

M4 必须逐帧调用，运行时 `frame_index` 来自 I2；跳帧或倒序会被拒绝。序列切换、图像版本、坐标、尺寸或类别模式改变会重置关联。丢失轨迹仅输出状态和历史检测引用，不绘制旧框。稳定版另传与 I5 同版本的 RGB，在移动目标框外估计背景运动；光流、RANSAC 或运动幅度检查失败时使用单位变换并记录原因。该图像平面补偿在 M4 内计算，不生成或使用外部 I4，不改变输入图像。首帧/版本切换不补偿；`motion.jsonl` 记录帧对、矩阵和质量诊断，I6 只在实际采用有效估计时标记补偿。仍未使用 ReID，单一全局变换不能消除深度视差，KITTI Road 独立图片不能用于跟踪验证。

## KITTI Road 图片输入

按 KITTI 原始目录准备 `data/raw/kitti_road/training/` 下的 `image_2/`、`gt_image_2/` 和 `calib/`，再运行：

```bash
python scripts/make_kitti_road_manifest.py
python scripts/run_m1_preprocess.py --manifest data/raw/kitti_road/manifest.yaml --sample-id um_000000 --max-frames 1
python scripts/run_m2_detection.py --manifest data/raw/kitti_road/manifest.yaml --sample-id um_000000 --max-frames 1
```

每张图片独立成样本，不提供视频时序或跟踪真值。检测仍用当前 M2 权重，不读取道路真值掩码。`evaluation/kitti_road.py` 仅提供本地图像平面的二值指标辅助，不等同于官方 BEV 评测或完整 E 层。通用自采视频入口尚未实现。

## 维护入口

| 内容 | 权威位置 |
|---|---|
| 协作者进入项目后的操作和检查 | [AGENTS.md](AGENTS.md) |
| M0–M5 主链路、模块职责和降级 | [模块规范](docs/architecture/02_模块规范.md) |
| I1–I9 字段、JSON 示例和对齐规则 | [接口规范](docs/interface/04_接口规范.md) + `src/twodups/contracts/` |
| 环境、数据、checkpoint 和协作约定 | [协作与复现规范](docs/team/01_协作开发与复现规范.md) |
| 当前 BDD100K 样本与下载方法 | [BDD100K 五段样本](docs/datasets/08_BDD100K_五段小样本.md) |
| 当前模块参数 | `configs/` |

`docs/reference/` 是历史调研，不作为当前实现要求。数据、权重、日志和输出均放在被 Git 忽略的目录中。

许可证见 [LICENSE](LICENSE)。

## 检测跟踪第一轮工程调参

已完成 5 个来源视频、10 个片段的对照；6 段调参、4 段来源隔离验证，白天固定 raw、夜间保留 M1 输出。暂定新建阈值 0.25、缓冲 45 帧，提高了检测保留，尚未证明身份准确率改善。[样本、参数与结果](docs/experiments/09_检测跟踪工程调参.md)。raw 策略仅用于实验，不修改 M0/M1 产品入口。

可选较大 COCO 预训练模型（未替换默认权重）：

```bash
mkdir -p checkpoints/m2_detection/yolo11m/v1
curl -fL https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11m.pt -o checkpoints/m2_detection/yolo11m/v1/yolo11m.pt
sha256sum checkpoints/m2_detection/yolo11m/v1/yolo11m.pt
python scripts/run_m4_tracking.py --sample-id 359ce11c-e2f58b33 --detection-config configs/m2_detection_yolo11m.yaml --max-frames 300 --output outputs/tracking/coco-m-demo
```

SHA-256 与配置值比较；适配器强制校验权重和类别模式。COCO m 没有泛交通标志类别，不能直接代替 BDD100K 专用 n 权重。

## BDD100K 专用 n/s/m 权重实测

后续权重对照与继续微调统一使用 BDD100K 专用 checkpoint；COCO 配置保留为历史基线。三套权重均已校验固定版本、SHA-256 和 10 类道路模式。

| 版本 | 配置 | 权重来源 |
|---|---|---|
| n | `configs/m2_detection_bdd100k.yaml` | [dronefreak/bdd100k-yolo11n](https://huggingface.co/dronefreak/bdd100k-yolo11n) |
| s | `configs/m2_detection_bdd100k_yolo11s.yaml` | [dronefreak/bdd100k-yolo11s](https://huggingface.co/dronefreak/bdd100k-yolo11s) |
| m | `configs/m2_detection_bdd100k_yolo11m.yaml` | [dronefreak/bdd100k-yolo11m](https://huggingface.co/dronefreak/bdd100k-yolo11m) |

[本轮实测数据与限制](docs/experiments/10_BDD100K专用权重对照.md)：同一批 10 片段，每模型 3000 帧、640 输入；白天固定 raw，夜间沿用原缓存输入。精度仅来自 5 个稀疏标注帧，不是全视频 mAP。该轮五帧 960 分辨率敏感性检查与上文后续 M0 至 M4 联调分开记录。

按配置指定路径取得 best.pt 并核对 SHA-256 后，可运行：

```bash
python scripts/run_m4_tracking.py --sample-id 359ce11c-e2f58b33 --detection-config configs/m2_detection_bdd100k_yolo11s.yaml --max-frames 300 --output outputs/tracking/bdd-s-demo
```

此入口仍沿用原 M1；本轮白天 raw 是实验输入策略，未修改 M0/M1 产品逻辑。三套权重均未提交 Git，也未因五帧精度结果自动替换现有默认配置。
