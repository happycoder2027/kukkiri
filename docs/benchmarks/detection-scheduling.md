# Lada 检测调度

RTX 5090，固定模型批大小 16，置信度 0.05。只使用仓库生成视频。每组取三次
完整扫描的中位数，包含解码、跟踪、检测进度写入和最终蒙版保存。每种模型分别
核对每帧原始框、分数和蒙版的哈希，再核对最终项目。各条路径的输出完全一致。

| 模型及生成输入 | 改动前 fps | 批量筛选候选框及蒙版优化 fps | 默认调度 fps | 提升 |
| --- | ---: | ---: | ---: | ---: |
| v4 Fast，720 帧密集样本 | 420.8 | 463.2 | 545.4 | 29.6% |
| v4 Fast，240 帧 H.264 | 544.4 | 545.2 | 555.5 | 2.0% |
| v4 Accurate，720 帧密集样本 | 416.2 | 459.5 | 515.8 | 23.9% |
| v4 Accurate，240 帧 H.264 | 485.6 | 513.6 | 530.9 | 9.3% |

候选框在批内集中筛选，NMS 仍然逐帧运行。模型提交下一批时，独立 CUDA 流回传上一批结果，
CPU 按源帧顺序打包、跟踪和写入续扫记录。CPU 也可以直接根据解码阶段的整数直方图判断切镜，
接近阈值时沿用原 CUDA 判定。异步提交遇到显存不足时由现有路径缩小批次并重试同一批帧。

Fast 密集样本中，进程平均使用的逻辑核心从 2.67 升至 3.34，短窗 GPU 利用率的三次中位数从
26.9% 升至 29.9%。单独采集的 120 帧 CUPTI 时间轴上，CUDA 显式同步调用从 526 次降到
147 次，超过 1 毫秒的无内核区间累计从约 250 毫秒降至 49 毫秒。采集有额外开销，时间轴
用于定位空档。剩余空档与主机提交许多短内核及逐帧 NMS 的同步有关，其中各自的生产耗时仍待拆分。

在另一个 CUDA 流上并行运行后处理导致 Fast 密集样本从约 537 降到 497 fps，已撤回。固定形状
CUDA Graph 只回放模型前向，早期独立实验中密集样本热跑从约 541 升至 588 fps。

```powershell
.local-runtime/python.exe scripts/benchmark_detection_scheduling_gpu.py --include-async --compare-cuts
.local-runtime/python.exe scripts/benchmark_detection_scheduling_gpu.py --include-async --model lada-v4-accurate
.local-runtime/python.exe scripts/benchmark_detection_scheduling_gpu.py --include-async --graph --trace
```

命令使用 GPU，并将数据保存到 `.devdeps/`。诊断时可用 `KUKKIRI_DETECT_ASYNC_DOWNLOAD=0`
关闭异步回传，或用 `KUKKIRI_DETECT_BATCH_POSTPROCESS=0` 单独关闭批量候选框筛选。

## 长片的 CUDA Graph

使用相同的两段生成视频各循环至约一分钟，在第 3,593 帧结束，覆盖最后一批 9 帧。正式路径分别
用默认的异步调度和 CUDA Graph 调度测量两次，取中位数。耗时计入本次扫描内的首次捕获、解码、
跟踪、续扫记录和最终项目保存。另跑逐帧检测哈希校验，每个计时结果也和基准项目逐字段比较。

| 模型及生成输入 | 异步调度 fps | 加上 CUDA Graph fps | 提升 |
| --- | ---: | ---: | ---: |
| v4 Fast，密集样本 | 573.5 | 621.0 | 8.3% |
| v4 Fast，H.264 | 677.9 | 695.8 | 2.6% |
| v4 Accurate，密集样本 | 535.9 | 626.9 | 17.0% |
| v4 Accurate，H.264 | 622.2 | 687.4 | 10.5% |

完整 batch 回放 223 次。捕获的中位耗时约 45–80 毫秒。以密集样本为例，Fast 的平均 GPU
利用率从 29.5% 升至 30.7%，等待输入从 0.05 秒升至 1.11 秒。Accurate 的 GPU 利用率从
61.8% 升至 66.5%，扫描进程平均 CPU 用量从 3.26 升至 3.73 个逻辑核，等待输入约 0.04 秒。
在 Accurate 上整卡采样峰值增加约 0.6–0.7 GiB。

Fast 密集样本用 4 个 CPU 准备线程复测后，等待输入从 1.11 秒降到 0.66 秒，准备阶段从
约 4.70 秒降到 3.65 秒，解码仍约 5.7 秒。端到端从 621.0 到 615.1 fps，默认保留 2 个线程。
这些阶段彼此重叠，阶段时间不能直接相加或等额计入总耗时。

CUDA 版 Lada v4 Fast 和 Accurate 的 batch 16 扫描在剩余至少 1,024 帧时自动尝试捕获一次。
形状、步幅、精度或设备变化时使用普通前向，尾批也走普通前向。捕获失败时在同一批继续普通前向，
后续显存不足仍可按原先策略缩小批次重试。捕获对象在扫描结束时释放。应用日志末尾记录
`graph_capture_s` 和 `graph_replays`，可用 `KUKKIRI_DETECT_CUDA_GRAPH=0` 对照普通前向。

```powershell
.local-runtime/python.exe scripts/benchmark_detection_scheduling_gpu.py --long-graph --repeats 2
.local-runtime/python.exe scripts/benchmark_detection_scheduling_gpu.py --long-graph --repeats 2 --model lada-v4-accurate
.local-runtime/python.exe scripts/benchmark_detection_scheduling_gpu.py --long-graph --repeats 2 --fixture dense --prepare-workers 4
```

## Fast v4 的解码与输入准备

在 RTX 5090 上使用相同的两段 3,593 帧生成视频，Fast v4，batch 16、置信度 0.12、
两个固定对象槽，两边都启用 CUDA Graph。在自带 PyAV 的严格解码路径上，8 个或更多逻辑核的
机器默认用 4 个解码线程、2 个 BGR 转换线程和 3 个输入准备线程，按源帧顺序解码、
跟踪和保存。

| 生成样本 | 上一版默认 fps | 新版默认 fps | 提升 | 等待输入 |
| --- | ---: | ---: | ---: | ---: |
| 密集样本 | 672.4 | 754.9 | 12.3% | 1.89 → 0.37 秒 |
| H.264 | 705.4 | 872.0 | 23.6% | 2.88 → 1.55 秒 |

两次完整扫描取中位数。原始逐帧框、置信度、蒙版哈希和最终项目完全一致。H.264 的取帧耗时
从约 0.94 秒降到 0.52 秒，BGR 转换从约 3.96 秒降到 3.08 秒，映射 NumPy 数组约 0.04 秒。
上述阶段有重叠。进程平均逻辑核用量从约 3.22 到 4.95，GPU 利用率从约 22.2% 到 24.8%。

| 新解码路径的输入准备线程数 | 密集样本 fps | H.264 fps |
| ---: | ---: | ---: |
| 2 | 720.5 | 792.6 |
| 3（默认） | 757.3 | 875.1 |
| 4 | 759.6 | 886.4 |

测试机器上第四个准备线程为两个样本多带来约 0.3% 和 1.3%，扫描进程平均多用约 0.2 个逻辑核。
日志分别记录 `codec_read_s`、`color_convert_s`、`ndarray_s`、`prepare_s` 和 `decode_wait_s`。
诊断时可用 `KUKKIRI_DETECT_FAST_INPUT=0` 恢复原线程配置。`KUKKIRI_DETECT_CPU_WORKERS`
可单独覆盖输入准备线程数。

```powershell
.local-runtime/python.exe scripts/benchmark_detection_scheduling_gpu.py --fast-input --confidence 0.12 --repeats 2
.local-runtime/python.exe scripts/benchmark_detection_scheduling_gpu.py --fast-workers --confidence 0.12 --repeats 2
```
