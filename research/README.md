# 研究审计包（探索性基线，2026-12-24）

本目录是对已有讨论与论文二静态审计 PDF 的只读整理。**本轮没有修改任何模型代码，没有运行任何新实验，没有挑选新数据集。** 目的只是把已有证据放到正确的认识论位置，并列出下一步需要核查什么、需要作者补什么材料。

## 与本仓库的关系（重要，避免混淆）

- 本 checkout（`/home/user/mcr2`，分支 `arena/0eb753e6-mcr2`，基线提交 `005c2f7`）是上游 MCR² 开源实现（`loss.py`、`train_sup.py`、`cluster.py` 等），**不是** PDF 所述的 `zentropy_project/`（论文一/论文二的自有代码，位于作者本机路径 `/Users/christina/.../zentropy_project`）。
- 因此 PDF 中的 `shared/coding_rate.py`、`paper2/*.py` 无法在本仓库直接运行或复核运行；本轮审计对象是 **PDF 第 1–22 页的逐字代码 + 第 22–47 页的结果摘要**，属于静态审计，不是复跑审计。
- 两套代码的 `eps` 约定不同，禁止混用参数含义：
  - 上游 MCR²：命令行 `--eps` 是 **eps²**（`train_sup.py:37-38`，默认 0.5；`loss.py` 中因子为 `p/(m*eps)`）。
  - 论文二 `shared/coding_rate.py`：因子为 `d/epsilon**2`，`EPS=1.0` 固定（见 `paper2_static_audit.md` §2）。

## 文件索引

| 文件 | 内容 | 状态 |
|---|---|---|
| `00_baseline_and_discipline.md` | 冻结的研究基线、探索/确认纪律、术语表（oracle / transductive / inductive） | 已冻结为当前讨论基线 |
| `paper2_static_audit.md` | 论文二静态审计表：目标、优化、表达、评估、基线、统计、可复现性逐项核查 + 结果复述 | 第一轮完成，待补原始 JSON 与生成器代码后复核 |
| `paper1_audit_status.md` | 论文一第一轮审计（生成器/特征代码/high-dim 结果已审，含标量 Z 总体不可分解析表） | 部分完成；Version B 脚本等仍缺（见该文件 §6） |
| `claim_cards.md` | 两篇论文各自的主张卡（候选故事、编码率的关键作用、待证优势、证伪条件） | 候选版，未锁定，未用确认性数据验证 |
| `optimization_audit_plan.md` | 目标/优化/表达/评估四类原因的区分方法、应记录的日志字段、判别性诊断清单（均未运行） | 计划，待作者确认后才可执行 |
| `experiment_registry.csv` | 已有实验登记表（标记为探索性）+ 后续登记模板 | 探索性条目已录入，待补原始文件哈希 |

## 当前结论（仅限探索性证据）

1. 论文二：现有证据支持"在固定候选划分集合上，ΔR 与语义划分有关、且存在近似等价划分使 ΔR 无法区分语义"，**不支持**"当前软门控/hybrid 优于同组件 GMM"的说法。原始 JSON 复核后：hybrid 的 β 对 **train** 结构的影响同样为零（lfit/ΔR 与 β 无关至小数位），且 β=0 与 β>0、与 sklearn GMM 不严格匹配，故"编码率无增量"只能限定在该流程内；direct-Q 的目标偏好已由逐运行 loss 证实，但错误几何形态无逐点证据、标待验证。冻结表见 `00_baseline_and_discipline.md` §6。
2. 论文二：direct-Q 的 500 步优化单调可核（frac=1.0）；hybrid/soft-gate 仍无完整损失曲线与分项梯度，有限差分只验抽查点梯度实现。
3. 论文一：窄结论成立范围仅限探索结果（标量 Z 特定任务碰撞已解析证实，范围不得扩大）；相对强协方差基线的优势未证；Version A 保持 oracle 标签；Version B 代码已审（训练窗拟合属实）、结果数值未交。
4. 两篇论文均保持独立研究线，不因本轮审计而合并或放弃。是否达到顶会/顶刊标准，现阶段探索性证据不足以判断。

## 下一步（需作者先回答 `paper1_audit_status.md` 与 `paper2_static_audit.md` §9 的问题）

1. 补交剩余材料：论文二 soft-gate 两项原始 JSON、symmetric 族结果、依赖锁定与参数选择记录；论文一 Version B 运行结果、责任度漂移结果、multiseed/sample-size/k-selection 结果、manifest 哈希（见各审计文件末节）。
2. 确认两个定义选择（`00_baseline_and_discipline.md` §7）：论文一统计量取中心化协方差还是未中心化二阶矩；论文二主设定取归纳式（建议缺省）还是 transductive。
3. 材料齐备后，先做 `optimization_audit_plan.md` 中的小规模判别性诊断（仍在开发/验证上，不动确认性数据），再决定改理论、改目标、改模型还是换数据。
4. 任何确认性实验必须使用未参与模型选择的种子/数据，并预先登记主要指标、基线、调参预算与非劣效差距（如适用）。
