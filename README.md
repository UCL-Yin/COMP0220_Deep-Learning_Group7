# CrisisMMD 数据准备与统一模型框架

本项目为课程的 Part A（二分类）和 Part B（五分类）提供统一的数据、冻结图片特征、文本模型、融合模型及实验记录。当前阶段用于准备数据、生成本组图片缓存并完成小规模试运行；正式三随机种子比较、测试集评估、错误案例分析和最终课程报告属于后续工作。

教师未提供缓存、统一排除名单或试运行耗时，因此由本项目按固定规则生成这些材料。实际完成情况、保留样本数、验证结果和耗时应查看运行产生的审计与结果文件，不能把源码中给出的期望数量当作已完成状态。

## 运行入口

在 PowerShell 中切换到项目目录，并始终使用项目虚拟环境。`run.py` 会加载本地 `src`，不需要执行 editable install。

```powershell
Set-Location -LiteralPath 'H:\UCL\Year3Term1\Deep Learning\Coursework'
.\.venv\Scripts\python.exe run.py download --root . --workers 12
.\.venv\Scripts\python.exe run.py prepare --root .
.\.venv\Scripts\python.exe run.py features --root .
.\.venv\Scripts\python.exe run.py verify --root .
.\.venv\Scripts\python.exe run.py pilot --root .
.\.venv\Scripts\python.exe run.py summarize --root .
```

按顺序执行：下载并核验原始文件，严格检查图片并建立公共样本清单，生成冻结 ResNet18 特征，再进行框架检查和试运行。下载可恢复；特征命令会复用校验通过的完整缓存，部分缓存会继续计算尚未完成的图片。失败下载必须先解决，不能通过删除对应样本来使流程通过。

图片服务出现限流时，下载器按 `Retry-After` 等待并继续；日志暂时没有增加不代表需要重启。再次运行会按已保存的哈希复用文件。

环境采用 Python 3.12、CPU 版 PyTorch 2.15 和 torchvision 0.29.2。设备检测到 NVIDIA GPU，但本项目当前安装与验证的是 CPU 路径，CUDA 尚未配置。可通过以下命令核查本机版本：

```powershell
.\.venv\Scripts\python.exe -c "import sys, torch, torchvision; print(sys.version); print(torch.__version__, torchvision.__version__); print('CUDA available:', torch.cuda.is_available())"
```

依赖声明位于 `pyproject.toml`，精确版本应以交付环境导出的 `requirements-lock.txt` 为准。虚拟环境本身不作为可移植交付物；换机器时需要使用兼容 Python 重建环境并按锁定版本安装。

已有 Python 3.12 时，可在项目目录执行 `py -3.12 -m venv .venv`，再执行 `.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt`。当前虚拟环境使用机器上已有的 Codex bundled Python 创建；该基础解释器被移除后，也需按此方式重建。

## 数据来源与统一样本

原始 agreed-label TSV 来自论文作者的 [multimodal_social_media 仓库](https://github.com/firojalam/multimodal_social_media/tree/8862149a36f485f980cfd6ac719cba65e296647c/data/task_data)，固定提交为 `8862149a36f485f980cfd6ac719cba65e296647c`。图片来自官方 [QCRI/CrisisMMD](https://huggingface.co/datasets/QCRI/CrisisMMD/tree/10a5626ba112ab9c50369c473a2062bcf205d708)，固定版本为 `10a5626ba112ab9c50369c473a2062bcf205d708`。六份 TSV 的 SHA-256 和预期行数已固定在下载模块中，每张图片另记录下载地址、字节数与 SHA-256。

| 任务 | 官方训练行数 | 官方验证行数 | 官方测试行数 | 目标 |
|---|---:|---:|---:|---|
| A | 9,601 | 1,573 | 1,534 | informative / not_informative |
| B | 6,126 | 998 | 955 | 五类人道主义信息 |

两任务的原始样本合计涉及 12,708 张不同图片，B 使用的图片包含在 A 中，因此只下载与缓存一次。以上是图片审计前的官方数量；审计后的数量以 `reports/data_audit.json` 为准。

原始 B 文件仍有八种标签。按[原论文第 3 节](https://arxiv.org/html/2004.11838)合并：`injured_or_dead_people`、`missing_or_found_people` 并入 `affected_individuals`；`vehicle_damage` 并入 `infrastructure_and_utility_damage`。不通过删除少数类来获得五分类。

每个任务内，文本、图片和融合模型均使用同一份处理后清单。图片不能严格解码时，相应样本会从该任务所有模型的输入中一致排除，并保留原因。下载失败或文件尚未到齐会阻止准备流程，不会自动变成排除项。官方划分、样本顺序和字符串形式的 tweet/image ID 均保留。详细协议见 [docs/DATA_PROTOCOL.md](docs/DATA_PROTOCOL.md)。

## 模型和训练约定

| 模块 | 统一设置 |
|---|---|
| 图片编码器 | ImageNet 预训练 ResNet18，`IMAGENET1K_V1`；冻结全部参数，evaluation 模式 |
| 图片输入 | 使用该权重对象的规定预处理；每张图片生成 512 维 float32 特征 |
| 文本表示 | 128 维可训练词嵌入；每个任务仅用训练集构建词表，上限 20,000，长度上限 64 tokens |
| TextCNN | 宽度 3/4/5 卷积、屏蔽 padding 的池化，投影为 128 维文本特征 |
| BiLSTM | 单层双向 LSTM，按真实长度打包，输出 128 维文本特征 |
| 融合 | 拼接 128 维文本与 512 维图片特征，再进入小型 MLP |
| 优化 | Adam，初始学习率 0.001，batch size 64，最多 20 epochs |
| 模型选择 | 验证集 macro-F1，patience 3，分数相同时保留更早 epoch |

TextCNN 与 BiLSTM 的输出宽度相同，因此替换文本编码器时，融合分类器的结构可以保持固定。同一 seed 下分类头还使用相同初始化。图片编码器不参与后续模型训练。A、B 分别初始化、分别建立词表和训练，避免任务之间混用 checkpoint。

配置集中在 `configs/default.json`。`text`、`image`、`fusion` 和 `majority` 共用训练入口；B 可通过 `--loss weighted` 使用只根据训练标签计算的类别权重。全部类别均计入 macro-F1，包括某个小规模子集中没有出现的类别。

## 后续正式实验的命令

以下命令属于正式实验示例，不是数据准备流程的一部分。先依据验证集确定配置，再按课程要求执行 seeds 0、1、2。

完整的八配置实验矩阵保存在 `configs/experiments.json`。`scripts/run_compulsory.ps1` 可顺序运行 24 次正式模型训练及 A 的多数类基线；默认只输出验证结果。所有设置确定后，可在首次正式运行时用 `-EvaluateTest` 明确请求最终测试。当前准备阶段不会自动执行这个脚本。

```powershell
.\.venv\Scripts\python.exe run.py train --root . --task A --architecture fusion --text-encoder cnn --seed 0 --run-type final --epochs 20
.\.venv\Scripts\python.exe run.py train --root . --task A --architecture fusion --text-encoder bilstm --seed 0 --run-type final --epochs 20
.\.venv\Scripts\python.exe run.py train --root . --task B --architecture fusion --text-encoder cnn --loss weighted --seed 0 --run-type final --epochs 20
```

普通训练和 pilot 只进行训练、验证及 checkpoint 选择。最终测试需要在正式运行时显式增加 `--evaluate-test`；debug/exploratory 运行不能请求测试集评估。准备阶段对测试图片做不使用标签、不更新模型的冻结特征提取，不构成测试集模型选择。

若已完成正式训练，可直接复用选定 checkpoint，无需重新训练：

```powershell
.\.venv\Scripts\python.exe run.py evaluate --root . --run-directory 'results/runs/替换为正式实验ID'
```

独立评估只接受完整、成功的正式运行。已有测试结果默认拒绝覆盖；必要的重复评估需同时给出 `--rerun --reason-for-rerun '原因'`，旧结果会保留，并对新增计算单独计量。

每次训练保存配置、实际样本选择、学习记录、验证集逐样本概率、指标、选定 checkpoint 和环境日志。小规模 pilot 的验证结果仅用于检查流程与估计耗时，不能作为完整训练结果或最终性能结论。

默认 pilot 对八个必做的可训练配置各运行 seed 0、512 条训练样本、256 条验证样本、2 epochs，并检查 A 的多数类基线。相同任务各模型使用相同子集。`reports/pilot_timings.csv` 保存实际耗时；完整数据耗时仅按样本数粗略外推，不能视为完整训练实测。已有 pilot 汇总时命令默认复用；确有必要重跑才加 `--rerun`。

## 环境影响记录

每次数据检查、特征生成、框架检查、pilot 和后续训练都通过运行追踪器登记。正常完成、提前停止、失败及中断的记录应保留。原始数据下载与依赖安装不计入模型开发能耗，本组生成图片特征的计算计入。

当前使用显式工程估算，而非功率传感器实测。`configs/environment.json` 中的默认假设为：

| 参数 | 当前设置 | 含义 |
|---|---:|---|
| CPU 功率与利用率 | 65 W × 0.5 | 通用假设，非本机实测 |
| RAM 功率 | 5 W | 通用假设 |
| PUE | 1.0 | 当前情景设置 |
| 中心总功率 | 37.5 W | 用于按运行时长换算能耗 |
| 能耗敏感性范围 | 中心值的 0.5–1.5 倍 | 情景范围，非统计置信区间 |
| 碳强度 | 130.96 gCO₂e/kWh | DESNZ 2026 发布的英国年度发电因子，使用 2025 数据；非实时电网测量 |

`kgCO₂e = kWh × 碳强度(gCO₂e/kWh) / 1000`。用户已确认在英国运行；因子来源和核算边界见 [UK_CARBON_FACTOR.md](docs/UK_CARBON_FACTOR.md)。该因子只涵盖发电，当前边界排除输配电、上游燃料和设备制造。碳强度上下界保持 130.96；能耗范围来自功率假设敏感性，并非官方统计置信区间。初期尚未确认地点时使用的 200 g 情景日志保留原值，`reports/emissions_recalculated.csv` 按实验 ID 关联英国因子的衍生重算值，不能将系数变更称为节电。若改用 GPU，需同步补足 GPU 能耗测量或估算，不能沿用仅 CPU 的功率边界。

## 重要文件

| 路径 | 用途 |
|---|---|
| `data/raw/annotations/` | 未改动的六份官方 TSV |
| `data/raw/images/data_image/` | 官方图片目录结构 |
| `data/raw/download_manifest.json` | 下载完成状态、来源和文件校验值 |
| `data/raw/sources/` | 来源 README、许可证及版本信息 |
| `data/processed/A/`、`B/` | train/dev/test 清单与训练集词表 |
| `data/processed/image_audit.json` | 每张图片的严格解码检查与哈希 |
| `data/processed/exclusions.jsonl` | 所有任务共用的排除记录；无排除时可为空 |
| `data/cache/resnet18/` | 512 维特征、image ID 索引、缓存元数据及完成状态 |
| `reports/data_audit.json` | 原始与保留数量、类别分布、划分重叠检查 |
| `reports/verification.json` | 框架检查结果和运行环境版本 |
| `reports/pilot_summary.json`、`pilot_timings.csv` | 小规模试运行、实测时长和外推假设 |
| `reports/environment_summary.json` | 保留失败运行的开发能耗与英国排放估算汇总 |
| `reports/preparation_status.json` | 数据、缓存、验证、试运行的整体状态 |
| `reports/figures/` | Matplotlib 生成的训练类别分布与试运行耗时图 |
| `results/runs/` | 逐次训练与验证输出 |
| `logs/environment/` | 登记、逐次 JSON 记录及 CSV/JSONL 运行汇总 |

不要提交 `.venv`、原始图片或下载缓存。保留代码、版本信息、配置、数据处理协议、实验日志和课程要求的选定模型及结果文件；复用数据与模型时保留引用和许可证。

