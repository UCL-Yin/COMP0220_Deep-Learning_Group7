# CrisisMMD 数据处理协议

本协议规定 Part A、B 使用的原始文件、标签映射、图片排除和样本身份规则，保证文本、图片及融合模型的比较基于相同数据。任何改变都应记录为新的协议版本，保留既有原始文件与审计结果。

## 固定来源与校验

| 资源 | 固定来源 | 校验方式 |
|---|---|---|
| agreed-label TSV | [作者仓库 data/task_data](https://github.com/firojalam/multimodal_social_media/tree/8862149a36f485f980cfd6ac719cba65e296647c/data/task_data)；提交 `8862149a36f485f980cfd6ac719cba65e296647c` | 六个预置 SHA-256 和官方行数 |
| CrisisMMD 2.0 图片 | [官方 QCRI 数据仓库](https://huggingface.co/datasets/QCRI/CrisisMMD/tree/10a5626ba112ab9c50369c473a2062bcf205d708)；提交 `10a5626ba112ab9c50369c473a2062bcf205d708` | 每文件来源、字节数、下载后 SHA-256；恢复时再次校验 |
| 原始发布地址 | [CrisisMMD 发布页](https://crisisnlp.qcri.org/crisismmd.html) | 保存原始归档和 split URL 供追溯 |

原发布服务器无法连接时，使用作者发布的相同任务 TSV 和官方 QCRI 图片来源。不能改用 Hugging Face 的 all-label JSON 充当 agreed-label TSV：两者的样本选择及标签用途不同。

下载模块只读取六个必做任务划分中列出的图片，共 12,708 个不同 image ID。图片路径直接取自 TSV 的 `image` 列，落盘时拒绝绝对路径和目录穿越。数据原文、图片 bytes、TSV 和 ID 不因模型偏好而修改。六份 TSV 复制到 `data/raw/annotations/` 后仍须通过原 SHA-256 校验。

`data/raw/download_manifest.json` 保存完成状态和失败项。重试失败的网络请求、限流、权限错误和未下载文件不属于“损坏图片”。缺失文件会阻止准备程序继续，不能以排除样本的方式掩盖下载不完整。

## 标签与官方划分

任务 A 直接使用 TSV 的 `label`，类别为 `informative`、`not_informative`。任务 B 先读取同一列，再按[Ofli 等人的论文第 3 节](https://arxiv.org/html/2004.11838)进行下述固定映射：

| 原始标签 | 五分类标签 |
|---|---|
| `affected_individuals` | `affected_individuals` |
| `injured_or_dead_people` | `affected_individuals` |
| `missing_or_found_people` | `affected_individuals` |
| `infrastructure_and_utility_damage` | `infrastructure_and_utility_damage` |
| `vehicle_damage` | `infrastructure_and_utility_damage` |
| `rescue_volunteering_or_donation_effort` | 原样保留 |
| `other_relevant_information` | 原样保留 |
| `not_humanitarian` | 原样保留 |

映射不删除任何行。审计前 B 的预期分布为：

| 五分类标签 | train | dev | test |
|---|---:|---:|---:|
| affected_individuals | 71 | 9 | 9 |
| infrastructure_and_utility_damage | 612 | 80 | 81 |
| rescue_volunteering_or_donation_effort | 912 | 149 | 126 |
| other_relevant_information | 1,279 | 239 | 235 |
| not_humanitarian | 3,252 | 521 | 504 |
| 合计 | 6,126 | 998 | 955 |

保留官方 train/dev/test 成员和原始顺序。不同任务的清单分开管理，不把两个任务合并后重新随机划分；任务之间同一图片的复用只用于节省下载与冻结特征计算。任务 A、B 的模型独立初始化和训练。

tweet ID 和 image ID 始终作为字符串。一个 image ID 只能对应一个图片路径；同一任务划分中重复的 tweet/image 对会触发错误，要求人工检查来源。训练集允许同一 tweet 对应不同图片，这属于原始数据组织，不能自行合并为一条记录。

## 图片检查与一致排除

图片检查同时执行 Pillow 的文件验证、重新打开后的完整解码以及 RGB 转换。不启用截断图片自动恢复，不仅根据扩展名判断有效性。有效图片记录尺寸、字节数和 SHA-256；不能解码的图片记录明确原因。

一张图片无效时，所有引用它的相应任务样本都进入 `exclusions.jsonl`，并从该任务的文本、图片、融合模型清单中一致排除。文本模型不能额外保留图片无效的样本，否则模态比较使用了不同数据。有效性规则不依赖样本标签、模型预测或性能。

最终原始数量、排除数量、保留数量和类别分布写入 `reports/data_audit.json`。排除记录可能包含同一图片在 A、B 的两条任务记录，因此“排除样本行数”和“无效图片张数”不是同一个统计量。

## 划分重叠与已知局限

程序按任务报告 train/dev/test 之间 tweet ID、image ID 和图片完整文件 SHA-256 的重叠。ID 不同的图片仍可能拥有相同文件内容；相同内容的跨划分重复必须在分析中披露，但为了保持课程指定的官方划分，不自动重新分配或删除这些记录。哈希检查只能发现文件 bytes 完全相同的图片，不能证明不存在裁剪、压缩或其他近重复图片。

部分原始 tweet 文本带有乱码或早期编码转换痕迹。原始 TSV 和清单保留原文，不进行无法核验的自动“修复”。模型侧的分词、大小写和 URL/mention 规范化属于明确的预处理步骤，不能反写原始数据。该限制应在最终报告中说明。

## 词表和冻结特征

每个任务分别只用处理后 `train` 样本建立词表，上限 20,000，预留 PAD 和 UNK，文本长度上限 64。dev/test 中未在训练出现的词映射为 UNK。所有模态及 TextCNN/BiLSTM 对照使用同一个任务词表。类别权重同样只根据实际训练标签计算。

图片采用 `ResNet18_Weights.IMAGENET1K_V1` 的[官方预处理](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)，冻结编码器并切换为 evaluation 模式，使用 inference mode 提取 512 维 float32 特征。固定的预训练编码器不会在验证集或测试集拟合参数，也不使用其标签。每张有效图片只生成一份特征；所有模型通过 image ID 索引取得同一条缓存。

缓存元数据包含编码器、权重校验值、预处理、库版本、图片审计哈希、特征维度、完成状态及最终文件校验值。源图、预处理或编码器配置变化时，不应静默复用旧缓存。部分完成的缓存保留已完成位置，重启后只计算其余图片；完整缓存应先校验再复用。

## 结果边界与记录

数据下载不产生模型性能结果。准备与缓存阶段的审计可以读取各划分的文件和标签以核验协议，但不能据此调整训练配置。pilot 只用于流程检查和耗时测量，模型选择只看验证集 macro-F1；正式测试需要显式启用，并在最终配置确定后执行。

本组数据检查、词表构建和图片缓存的计算纳入模型开发日志；失败和中断也保留。当前能耗与碳排放使用 `configs/environment.json` 的明确情景假设，不能描述为传感器实测或已核实的地区碳强度。任务间共用的缓存成本只计一次，避免在 A、B 两个任务中重复累加。

原始数据属于 [QCRI 数据卡所列 CC BY-NC-SA 4.0](https://huggingface.co/datasets/QCRI/CrisisMMD/blob/10a5626ba112ab9c50369c473a2062bcf205d708/README.md)；下载目录保留其许可证和来源说明。引用数据时同时注明 Alam 等（2018）的 CrisisMMD 论文，以及 Ofli 等（2020）的多模态基线论文。代码提交不应包含原始图片归档。
