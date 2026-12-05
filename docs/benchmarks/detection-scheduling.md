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
CUDA Graph 只回放模型前向，密集样本热跑从约 541 升至 588 fps，约需额外 72 毫秒冷启动捕获。
该实验保留在基准脚本，默认调度不启用 CUDA Graph。

```powershell
.local-runtime/python.exe scripts/benchmark_detection_scheduling_gpu.py --include-async --compare-cuts
.local-runtime/python.exe scripts/benchmark_detection_scheduling_gpu.py --include-async --model lada-v4-accurate
.local-runtime/python.exe scripts/benchmark_detection_scheduling_gpu.py --include-async --graph --trace
```

命令使用 GPU，并将数据保存到 `.devdeps/`。诊断时可用 `KUKKIRI_DETECT_ASYNC_DOWNLOAD=0`
关闭异步回传，或用 `KUKKIRI_DETECT_BATCH_POSTPROCESS=0` 单独关闭批量候选框筛选。
