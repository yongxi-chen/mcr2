# 论文一审计（第一轮，2026-12-24 第二批材料）

## 1. 本轮收到的材料与溯源

作者补交 6 个文件（存于会话上传目录，未写入本仓库代码区；sha256 供溯源）：

| 文件 | sha256（前16位） | 内容 |
|---|---|---|
| `generate_data.py` | `343d0a326c61de60` | 全部合成生成器（论文一窗口任务 + 论文二层级数据，共用） |
| `metrics.py` | `39bd3759d99b8413` | 聚类指标（见论文二审计补充 §10.3，同时解决其 Q3） |
| `extract_features.py` | `904b165ff574420c` | 论文一窗口特征提取（F1–F6 与基线特征） |
| `high_dim_go_no_go.json` / `.md` | `3887bdd53d7a8a71` / `bb9bd471300a72b1` | 高维 d=64 go/no-go 实验（5 种子）原始结果 + 汇总表 |
| `data_manifest.json` | `839b577784583a14` | 数据版本/划分/标准化政策与 24 个数据文件的键与形状清单 |

**仍缺失**（影响下述结论的闭合）：Version B 的 GMM 拟合脚本（参数与“只在训练窗口拟合”的代码证据）、high-dim 实验主脚本（分类器、估计器实现、d=64 数据生成、`fallback_rates` 定义）、`multiseed_summary`、`sample_size_curves`、`k_selection` 结果、control 任务（corr_sign/null/prob_corner）的实际运行结果。这些到位前，论文一结论只能停在"代码与已给结果的静态审计"层。

## 2. 生成器与任务设计审计（`generate_data.py`）

结构：4 个叶簇 A1/A2/B1/B2，均值沿第 0 维分离（`mean_scale=1.4` 时为 −4.2, −2.1, +2.1, +4.2；第 1 维小偏移），基础协方差为三叶相同的对角阵（var 0.4, 0.25, 0.1×6）。窗口任务由两个状态参数 `(means, covs, probs)` 定义，7 个任务中**means 跨状态恒定**，状态差异只在 probs 和/或协方差：

| 任务 | 状态差异 | 设计意图（审计推断） |
|---|---|---|
| prob | p: [0.4,0.3,0.2,0.1] ↔ 反序 | 熵不变、均值不变，信号在组态概率的方向 |
| cov | A1 的 var(dim1) 0.25→1.0、var(dim2) 0.1→1.0 | 组内协方差变化 |
| both | 两者叠加 | — |
| corr | A1/A2 间在 dims0–1 交换“相关（ρ=0.6）/独立”（边际方差同为 0.5） | 谱结构交换：总谱不变、归属交换 |
| corr_sign | A1/A2 间交换 +ρ/−ρ（特征值相同） | 中心化二阶矩层面不可见的方向对照 |
| prob_corner | 4 簇在 2-D 方阵角点，p 在对角方向间翻转（等熵、等均值、等边际方差） | 标量汇总应失效的对照 |
| null | 两状态完全相同 | 假阳性控制（结果未给） |

窗口生成：每窗状态先定、窗内观测 iid 抽样（先抽组分标签再抽高斯），故**窗间独立**；manifest 的窗级分层划分（360/120/120、窗不重叠、scaler 只在训练窗拟合）与生成方式匹配，合成数据上无同源泄漏。真实数据迁移时须改为按独立来源（患者/供体等）分组，此纪律不变。

## 3. 特征代码审计（`extract_features.py`）

### 3.1 特征清单与冗余（代码级确认）

13 个特征组，维度在 `FEATURE_DIMS` 中按 d=8 写死（stats 16、cov_full 36、prob_group_cov 148 等；d≠8 时该字典失效，函数本身动态计算）：

- F1 `prob`(4)；F2 `leaf_rates`(4)；F3 `prob_plus_rates`(8)；F4 `prob_weighted_entropy`=[p, pₖRₖ, H](9)；F5 = F4 再加 Z(10)；F6 `prob_group_cov`=[p, 各组中心化协方差上三角](148)。
- 基线：`stats`(16)、`cov_full`(36，窗整体中心化协方差)、`whole_rate`(1)、`zentropy_scalar`(1)、`zentropy_vector`(6)、`zentropy_decomposed`(5)。
- **冗余是代数恒等式，不是经验相关**：`weighted_rates = p·leaf_rates`；`Z = H + Σ pₖRₖ`；`zentropy_vector=[Z, H, pR]`、`prob_weighted_entropy_Z` 把 Z 作为额外一列拼进 F4。F5 相对 F4 零新信息；向量版中 Z 与 (H, pR) 线性相关。论文不得把这些写成独立证据；做消融时"去掉 Z 列"在期望上应无变化（正则化细节除外），可作代码自检。
- 例外处理与论文二一致：组权重 ≤1e-12 时该组 rate/cov 置 0（`leaf_rates[k]` 留 0、`_weighted_cov` 返回零阵）。退化窗的评估须注意此定义。
- **适用范围注记（修正此前表述）**：F5 的 Z 列、向量版中的 Z 都是已有特征的代数组合，在**信息量**层面无新增；但冗余特征仍可能改变有限样本下分类器的正则化路径与有效权重分配（例如 L2 正则下重复列改变隐含先验），故"信息冗余"不自动等于"实验表现完全相同"。写作时应表述为"不含新增信息（代数上），经验差异（如有）只能归因于有限样本/正则效应"，不得当作独立信息增益，也不得先验断言其必然零效应。

### 3.2 未中心化 leaf_rates 的几何后果（本轮最重要发现）

`leaf_rates[k] = coding_rate(X, weights=qₖ)`，用的是**未中心化**二阶矩 `M = μμᵀ + Σ`，而同一文件里的 `cov_full` 与 F6 的 `_weighted_cov` 用的是**中心化**协方差。同一特征集内两种几何混用，须在方法节明说。准确的机制表述（行列式引理，c=d/ε²）：

$$\log\det(I+cM)=\log\det(I+c\Sigma)+\log\!\big(1+c\,\mu^\top(I+c\Sigma)^{-1}\mu\big)$$

即均值项与协方差结构**通过 log-det 中的 $(I+c\Sigma)^{-1}$ 加权发生相互作用**——这不是字面上的 μΣ 乘积项，log-det 也不能分解为"协方差部分 + 均值部分"两个独立可分量之和后再分别解释。窗口任务中各叶均值很大（|μ| 最大 4.2，`μμᵀ` 的 (0,0) 元 ≈17.6，远大于协方差条目 ~0.1–1.0），后果有三：

1. **leaf rate 的组间差异主要由均值几何决定，与状态无关**。解析计算（生成器默认参数、总体量）：基础状态下各叶未中心化 R 为 [4.802, 4.216, 4.151, 4.821]，而中心化 R 四叶全同为 3.030。Rₖ 本质编码了 μₖ 的范数/朝向，不是"组内可压缩性"的纯度量；行文若称 leaf rate 反映组内协方差结构而不加限定，是误述。
2. **协方差信号被均值稀释且不对称**。corr 任务（A1↔A2 交换相关结构）：未中心化 ΔR 中 A1 仅变 −0.004（5.0563→5.0603）、A2 变 +0.103；若用中心化协方差，两叶对称地各变 ∓0.131。机理是上式：第二项中 μ 经 $(I+c\Sigma)^{-1}$ 加权，Σ 的变化在 μ 方向上的投影大小取决于 μ 的朝向（A2 的 μ=(-2.1,0.7) 与 A1 的 μ=(-4.2,0) 不同），信号不对称是这一加权的结果，而非"协方差信号本身"的不对称。
3. **corr_sign 在中心化层面完全不可见、在未中心化层面靠上述相互作用才可见**：中心化 R 两状态逐叶相同（Σ 的特征值不变）；未中心化时仅 A2 变（4.297→4.566），A1 不变——A1 的 μ 沿 e1 轴，二次型只见到 $(I+c\Sigma)^{-1}_{11}$，对 2×2 块而言其只依赖 Σ₀₁² 与对角元，故符号翻转不变；A2 的 μ 含 e2 分量，见到交叉元，符号翻转改变二次型。于是"zentropy 能测 corr_sign"若成立，机制是均值项与协方差结构在 log-det 中的相互作用，与编码率的协方差谱解释无关，且对均值设定脆弱（均值为零时信号消失）。写论文时这条必须讲透，否则是解释错误。

### 3.3 总体量解析表：标量 Z 何时有信号（生成器默认参数，ε=1，d=8）

下表为两状态的总体特征值（解析计算，非数据实验）：

| 任务 | H（两状态） | Z（状态0 → 状态1） | pR 向量是否可分 | 审计含义 |
|---|---|---|---|---|
| prob | 1.280 → 1.280（同） | 5.778 → 5.777（差 0.001） | 是（大幅重排） | 标量 Z 近乎不变：p 反序与 Rₖ 近对称使和几乎抵消。**标量失效、分解向量有效**，为设计本意 |
| cov | 1.386 → 1.386 | 5.884 → 6.222（差 0.339） | 是（仅 A1 分量变） | 标量在此任务有信号 |
| both | 1.280 → 1.280 | 5.778 → 5.912（差 0.134） | 是 | 标量部分有效 |
| corr | 1.386 → 1.386 | 6.138 → 6.165（差 0.027） | 是但弱（信号集中在 A2 分量 +0.025） | 标量信噪比差；中心化版本下信号对称分布，未中心化使其单边化 |
| corr_sign | 1.386 → 1.386 | 6.097 → 6.164（差 0.067） | 是但仅经 log-det 中均值项与协方差结构的相互作用（见 3.2-3） | 中心化 R 完全不变；不得宣称谱信号 |
| prob_corner | 1.194 → 1.194 | 5.338 → 5.338（**全等**） | 是（对角分量互换） | 标量与 H、逐叶 R 全部不变，只有 assignment 信息在向量里 |
| null | 1.386 → 1.386 | 5.884 → 5.884 | 否 | 健全性控制 |

结论（可直接支撑论文叙事、且先于任何数据）：**单一叠熵标量 Z 在 prob 与 prob_corner 上总体量即碰撞、不是这两个任务的状态编码**，corr 上信号被和式稀释；分解保留量的向量 `(H, pR)` 在总体层面可分（corr_sign 除外，其可分性依赖未中心化相互作用）。这与基线中"标量丢信息"的窄结论一致，且现在有了构造性证明（解析总体量），不再只是经验说法。**范围必须收窄**：这只证明"Z 在这些特定任务上不是一一对应的状态编码"，不能扩大为"所有任务中分解向量都优于标量"——cov 任务上标量在总体层面可分（差 0.339），有限样本下孰优孰劣取决于估计噪声与任务，须逐任务报告。同样地，这些任务是为演示此点而构造的，**不能**据此宣称分解向量优于强协方差基线（F6/cov_full 在总体层面也能分开全部任务，包括 corr_sign 的方向）。

### 3.4 Version A / B 的审计状态

- Version A（`window_features`/`extract_all`）：用生成组分标签 `obs_comp` 的硬 one-hot，属 oracle，代码路径清楚，须按诊断标注，不得进入可部署主张。
- Version B：`extract_features.py` 只接收现成的软责任度 q。第三批材料补交了拟合脚本 `run_baselines.py`，代码层已审（细节见 §7.1）：GMM 确在训练窗上拟合、原始观测、4 组分 full 协方差、`reg_covar=1e-6`、`n_init=5`；未显式设置的 `tol/max_iter/init_params` 走 sklearn 默认值（须以所用版本记录）。状态更新为：**代码已审通过（训练窗拟合属实），但该脚本的运行结果 JSON 本批未提供**，Version B 的性能数字仍标"待核"。
- 分类器同样在 `run_baselines.py` 中（StandardScaler 训练窗拟合 + LogisticRegression，细节见 §7.1）。

## 4. high-dim go/no-go 结果复算（d=64，oracle 组，5 种子 300–304）

实验口径（JSON config + md）：corr 谱交换任务，组标签为真实生成组（**oracle 诊断**，非 Version B）；每窗特征均为同一种 9 维 `[p, pₖRₖ, H]`，差别只在 Rₖ 所用协方差/二阶矩估计器（sample 样本、lw、oas、lowrank）；窗长 n∈{20,50,100}（每窗每组约 n/4 个观测）；窗口 600，测试 ACC 分母由逐种子值推得为 120（值皆为 k/120）。

复算结论：

1. **md 表格数值与 JSON 逐种子值一致**（均值/std/配对差可复现到小数位）。估计指标 `p_rmse` 四个估计器逐位相同——因为 p 来自 oracle 组均衡设计，与估计器无关，属预期。
2. **配对区间用的是 z=1.96，种子数仅 5 时应为 t₄=2.776**（区间宽约 42%）。用 t 区间复算后两条主结论不变：n=50、100 时 sample 显著差于 lw/oas（t 区间仍远离 0）；全部 n=20 的比较与全部 lowrank 比较仍不显著。确认性阶段须改 t 或 bootstrap（见基线 §5）。
3. **主要结果**（测试 ACC 均值±std）：n=20 时四者 0.52–0.58（与chance 0.5 难分）；n=50 时 sample 0.537±0.030、lw 0.683±0.048、oas 0.708±0.057、lowrank 0.552±0.055；n=100 时 sample 0.493±0.053、lw 0.817±0.058、oas 0.822±0.055、lowrank 0.480±0.051。后两档 sample−lw/oas 配对差 −0.15/−0.17（n=50）、−0.32/−0.33（n=100），5/5 种子同向。
4. **sample 估计器的灾难性偏差可解释且预期**：每组样本量约 5–25 << d=64，样本二阶矩秩亏，`logdet(I+cM)` 被系统性低估（R_bias −55.7→−31.9 随 n 增大而绝对值减小），且 `R(·)` 的凹性使有限样本 plug-in 另有 Jensen 低估。此实验量的是"秩亏下 plug-in 编码率"，不是编码率概念本身。
5. **`R_rmse` 不能当分类质量的代理**：n=100 时 lowrank 的 R_rmse 最好（2.22 < oas 2.81 < lw 3.50）但分类 ACC 为 chance（0.480）。因为 R 的 RMSE 由量级大的无关分量（均值/发散方向）主导，低秩近似恰好抹去 discriminative 的相关方向而 RMSE 几乎不变。论文若报告估计误差，须同时报告下游任务表现并讨论此脱钩。
6. **`fallback_rates` 无法审计**：仅 n=20 时非零（每种子 45–57），且 lw/oas/lowrank 三者逐种子**完全相同**、n≥50 全零；分母（每窗？每窗×组？全部窗？）与触发条件未在 JSON 中定义，主脚本未提供。数值相同提示触发发生在估计器分派之前的公共路径（如组样本量门槛），但不能断定。
7. **存储数字有内部不一致**：JSON 存 `lowrank_group_rep_floats=1288`，md 写 "~780 floats (~3.1 KB)"（按 float32）；`full_group_cov_floats=8320` 与 4×2080（d=64 上三角数）一致，md 的 33.3 KB 是 float32 口径；"compact 9 floats (36 bytes)" 亦 float32。低秩表示在 md 与 JSON 间差 508 floats，须以主脚本为准更正其一，且论文字节账须统一精度并含全部必要开销（见下）。
8. **此实验不能支撑压缩 Pareto 主张（S1-A）**：四个估计器最终都只存 9 个标量，比较的是"在窗内把 Rₖ 估准的程度"，不是"存摘要 vs 存协方差再分类"。与强基线（cov_full/F6 分类器、或存全协方差后用 lw 估计）比较的实验不在本材料中；且组标签 oracle，离可部署版还有一步（见 §3.4）。把本结果叙述为"摘要优于协方差基线"是范畴错误；准确表述只能是"oracle 分组下，摘要的 Rₖ 须经收缩估计、不能用样本 plug-in（d>>每组n 时）"。
9. **运行时间**（ms/窗）：sample ~0.2、lw ~2.2–3.2、oas ~1.9–2.7、lowrank 0.35–1.2。lw/oas 的墙钟成本约样本法的 10 倍，论文报 Pareto 时须并列报告。

## 5. `data_manifest.json` 审计

- 记录了 5 个数据版本（easy_v1 seed0、corr_v1 seed100、control_v1 seed101、difficulty seed100、subspace seed100）、划分与标准化政策，以及 24 个 .npz 文件的键清单与数组形状（窗数据 600×{100,30,50}×8、层级数据 2000×8/6/2，索引长度与 360/120/120、1200/400/400 一致；标量字段 shape 为 []，即 0 维数组存值）。
- **缺失**：无文件内容哈希（sha256）、无文件大小；逐文件 seed/noise/rho 的**数值**不在 manifest（只在版本级与文件名中）；各 .npz 内部标量值无法从 manifest 核对。确认性阶段须补哈希与逐文件参数表，否则"用了哪一版数据"不可追溯。
- **版本漂移**：manifest 写的 paper2 划分为 60/20/20（1200/400/400），与论文二 PDF 后期脚本（20-seed/hybrid/gate 的 60/10/10/20 四分）不一致；manifest 应标注版本日期或改为按实验登记（以 `experiment_registry.csv` 为准）。
- standardization 三条记录（分类器 scaler 只拟合训练窗、GMM 用原始观测、聚类用原始特征）与已审代码方向一致，但 GMM 条目无参数细节（同 §3.4）。

## 6. 论文一第一轮结论（分层）

**代码/数学层（已审实）**
1. 标量 Z 总体不可分于 prob（差 0.001）、prob_corner（全等）等任务；分解向量在总体层面可分（corr_sign 例外说明见下）。"标量丢信息"从经验观察升级为构造性解析结论。
2. F5/Z 列等冗余为代数恒等；F6 与 cov_full 用中心化几何、leaf_rates 用未中心化几何，混用须明示。
3. corr_sign 的未中心化可分性来自均值项与协方差结构在 log-det 中的相互作用（式见 §3.2，A2 的 μ 含 e2 分量故见到交叉元、A1 沿 e1 轴故对符号不变），中心化谱上严格不变——这是解释纪律的红线。

**结果层（探索性，单实验）**
4. high-dim oracle 摘要在 n≥50 时，lw/oas 估计的下游分类显著优于样本 plug-in（t 区间复核后仍成立）；lowrank 的"低 R_rmse、高失效分类"证明估计误差不是下游质量的代理。此结果不构成对任何强基线分类器的比较。

**待检验层（未审实）**
5. Version B 的运行结果数值（代码已审，见 §7）；`multiseed/sample_size/k_selection` 的窄结论复现；S1-A/S1-B/S1-C 主张卡中哪一条能成立。

**仍缺材料**：Version B 与 high-dim 之外的运行结果（multiseed/sample-size/k-selection/control 任务结果）、manifest 的哈希与逐文件参数。§3.4、§4.6、§4.7 的未审项已由第三批材料部分销账，见 §7。

## 7. 第三批材料补充审计（2026-12-24）

新材料 sha256 前缀：`run_baselines.py` `1e89ac20003d67e7`、`diagnose_gmm_shift.py` `1b6dd0aaab85e250`（用户消息中该文件名出现 3 次，上传目录仅一份）、`high_dim_go_no_go.py` `76330c1b8ad5e538`、`make_windows.py` `e1d41b410490ddc6`、`make_corr_windows.py` `45992a0832fa6873`、`make_control_windows.py` `90f9e0a174f1518d`。`extract_features.py`、`generate_data.py`、`data_manifest.json` 与第二批哈希完全相同，为重传，无变化。

### 7.1 Version B 代码审毕（`run_baselines.py`）：训练窗拟合属实，结果未交

- GMM：`GaussianMixture(n_components=4, covariance_type=full, reg_covar=1e-6, n_init=5, random_state=seed)`，在**训练窗**的全部观测（360×100，展平、原始尺度）上 `fit`（`fit_gmm_representations`）；`tol/max_iter/init_params` 未显式设置，用 sklearn 默认（数值依版本，须在依赖锁定中补记）。docstring 记录了"原始观测不用标准化"的理由（标准化会让 62/6 个噪声维与信号维等权、full 协方差 EM 卡在坏局部最优）——这是基于探索的建模选择，论文方法节应如实写明，不得写成先验设定。代码还断言了责任度有限性与行和（`responsibilities_valid`），并存储以真组分为参照的 train/test 组恢复诊断（仅诊断）。
- 分类器（全部特征组同口径）：`StandardScaler`（训练窗拟合）→ `LogisticRegression(max_iter=2000, random_state=seed)`，默认 C=1.0（solver/penalty 用 sklearn 默认，未显式写出）；**仅 F6 例外**：C 在 {0.001,0.01,0.1,1,10} 中按 val 准确率选，best_clf 直接复用（已在 train 拟合）。不公平性方向对新方法保守（强基线 F6 获得额外调参预算，其余特征固定 C），但论文比较表须披露此不对称；tie 时取网格中第一个（最小 C）。
- 主入口 `main()` 以 seed=0 运行三个数据组（easy_v1/corr_v1/control_v1）的全部 `paper1_windows_*.npz`，结果写入 `results/paper1/`——**该结果 JSON/md 本批未提供**，故 §3.4 的"数值待核"状态不变。另注意本脚本每个数据集只用单个数据文件 + 固定 GMM/分类器种子，无跨种子重复；`multiseed_summary` 若存在应来自未交的另一脚本。
- 数据生成溯源由此闭合：`make_windows.py`（easy，seed=0）、`make_corr_windows.py`（corr，seed=100，prob_new/corr ρ∈{0.2,0.4,0.6}/窗长{100,50,30}，划分种子 100%100=0）、`make_control_windows.py`（control，seed=101，划分种子 1）——三个脚本都调用已审生成器并以 `make_splits` 做窗级 60/20/20 分层。同一划分种子（easy 与 corr 均为 0）作用在不同 y 序列上，无跨数据集泄漏问题。

### 7.2 `diagnose_gmm_shift.py`：诊断脚本已审，结果未交

脚本本身即提出了一个重要审计假设：同一真实组分下、不同窗口状态的 GMM 平均责任度若移动，说明软分组把"真实成员归属"与"组内分布失配"混在一起。用现行设定复核：GMM 在训练窗拟合，而训练窗混有两状态（各 50%），组分协方差是两状态协方差的池化估计；corr_sign 两状态下 A1/A2 的协方差符号相反，池化协方差的交叉元近零。测试时按状态分组看责任度，正可测出失配泄漏。脚本只针对 corr_sign、只用 test 窗、只输出均值责任度表。**其结果 JSON/md 未提供**，故"责任度是否随状态漂移、漂移多大量级"仍待数值；这也是 Version B 可信度审计的关键一环（若漂移显著，Version B 的 leaf_rates 信号里混有分组漂移的贡献，与 oracle 版的纯组内信号不可直接比）。

### 7.3 high-dim 主脚本审毕：fallback 与存储冲突的来源已定位

- **fallback 定义销账**（§4.6）：`estimator_rates` 中每窗每组若观测数 m≥2 才计算 lw/oas/lowrank；m<2 时三者一律回退到 sample 的未中心化速率并计数 `fallback[e]+=1`。因此三者计数逐种子完全相同、且只在 n=20 出现（期望计数与二项分布一致：每组 N(20, 0.25)，P(m<2)≈0.0243×2400≈58，与观测 45–57 同量级；n=50 期望约 0.02）。字段名 `fallback_rates` 实为**计数**，分母为每种子×尺寸的窗×组实例数 2400。另注意 m=0 时代码在 sample 计算前 `continue`，该组速率对四估计器均为 0（pₖ=0 故 pR 贡献为 0）且不计入 fallback——m=0 与 m=1 的处理不对称，论文须一句话交代（n=20 时 m=0 期望约 7.6 个实例/种子）。
- **估计器定义**（终版口径）：sample = 未中心化样本二阶矩直接 plug-in；lw/oas = sklearn `LedoitWolf()/OAS()` 在组内观测上拟合得到的**中心化**收缩协方差 **+ 经验均值外积** `μμ̂ᵀ`；lowrank = 中心化后 rank-2 SVD 近似（前 2 个主方向 + 各向同性残差噪声地板 `(trace−top)/(d−r)`）+ 同样均值外积。注意 lw/oas/lowrank 都用经验组均值 μ̂（m≈5–25、d=64 时 μ̂ 本身噪声不小），且三者与 sample 的"均值处理"并不等价（sample 用原始二阶矩，其经验分解为中心化样本协方差 + μ̂μ̂ᵀ；其余估计器先对协方差做收缩/低秩处理再加同一 μ̂μ̂ᵀ），比较时须写明。
- **存储冲突来源定位**（§4.7）：JSON 的 `lowrank_group_rep_floats = 4*(D + 2*2*D + 2) = 1288` 是脚本公式；md 的 "~780 floats" 是脚本生成 md 时的硬编码字符串，与公式不一致。从表示充分性看，最小充分集为每组 {均值 64, 基矩阵 V 64×2=128, 特征值/噪声地板等约 3} ≈195/组，×4=780——即 md 的 780 对应"只存一份基"，JSON 公式把基计了两次（2×2×D）。两者都是一种约定，但同一 artifact 之间不能并存；论文须选定一种并写清存什么（是否含均值、基是否需存特征值等）。同理复核其他存储数：full group cov 8320 = 4×2080 只计了中心化协方差上三角，**未计组均值 4×64=256 floats**（要从中复现 uncentered 速率必须有均值），完整口径应为 8576；compact 9 floats 是特征向量长度而非最小存储（H 可由 p 导出、p 和为 1，最小 8）。这些差额很小，但 Pareto 账必须按完整部署口径统一精度（float32/float64）后重列。
- **总体信号量级与分类结果之间的未解矛盾（新增待核项）**：按脚本自己的 `_theory` 计算总体速率，两状态间未中心化 R 差仅 A1 +0.018、A2 +0.070（基线约 68；中心化口径差为对称的 ∓0.219），即 pR 的总体状态差在 0.005–0.018 量级；而 lw/oas 在 n=100 达到 ACC≈0.82。序列内的线性分类器只能利用各估计器`期望特征`的状态差。现有 JSON 只存了跨组跨状态池化的 RMSE/bias，未存逐状态逐组的期望特征，因而无法从工件判断：0.82 的信号来自 (a) 收缩后每窗特征方差极小、使 0.01 量级的总体差可分；还是 (b) 有限样本估计偏差的**状态差异**（differential bias，如 shrinkage 强度随 corr/ind 结构而变）被分类器利用。两者对论文的含义完全不同（(a) 是估计方差故事，(b) 是估计器伪影故事）。在补充逐状态特征均值表之前，此实验的解释须标"机制待核"，不得写成"收缩估计恢复了总体编码率信号"。（已排除的解释：脚本内无窗间泄漏——估计逐窗独立、scaler/分类器只用 train、val 未被 high-dim 脚本使用（`line_features` 只拟合 train、评 test）；`make_splits` 为窗级划分。）
- 交叉确认：脚本的 paired CI 确为 `1.96*sd/sqrt(n)`（与 §4.2 复算一致），md 存储字符串确为硬编码（与 §4.7 一致），两处均为脚本层面的待修正项，修正后重跑即闭合（属方法学修正，非新故事）。

### 7.4 对 §6 的增补

- §6 代码/数学层第 2 条补充：F5/Z 列的信息冗余不排除有限样本正则效应（见 §3.1 注记），经验比较须逐任务报告。
- §6 待检验层第 5 条更新：Version B **代码**已审（训练窗拟合属实，§7.1），缺的是其结果数值与责任度漂移诊断数值（§7.2）；high-dim 的 fallback/存储口径已由脚本定义销账（§7.3），但其分类信号的机制（总体差 vs 差异偏差）待逐状态特征表核实。
- §6 结果层第 4 条限定：t 区间结论以脚本口径为准仍成立，但 lw/oas 在 n≥50 的增益在机制核实前只能陈述为"该流水线下测试 ACC 更高"，不能归因为"更准地估计了总体编码率"。

## 8. 第四批材料补充审计（2026-12-24：分支 zip 上传 `paper1.zip`/`paper2.zip`）

用户将两个 zip 推送到本分支根目录（提交 `c6a472b`）。包内仅含 `paper1/`、`paper2/` 代码目录的 .py 文件与 `__pycache__`/`.DS_Store`/`__MACOSX` 残留，无 results、无 shared/、无 data_manifest。已将 .py 解压落位到 `zentropy_project/paper1|paper2/`（排除 pycache 与 macOS 残留），并把此前附件中的 `shared/generate_data.py`、`shared/metrics.py`、`data_manifest.json` 及三份结果 JSON 归入对应目录。**仍缺 `shared/coding_rate.py` 的独立文件**（仅有 PDF 逐字文本）。

与此前附件哈希比对：`extract_features.py`、`run_baselines.py`、`high_dim_go_no_go.py` 与附件逐字节一致，无版本漂移。

新增已审脚本（结果 JSON/MD 均不在包内，状态为"代码已审、数值未交"）：

- **`run_multiseed.py`**：10 数据种子（100–109）× 5 配置（prob_new/corr/corr_sign/prob_corner/null），Version A/B 双版本、全部 13 个特征组、逐种子 test ACC/F1 落盘（mean±std 汇总，值数组保留）。GMM 与分类器种子固定为 0（只变数据种子），划分种子 = 数据种子 %100。产出 `multiseed_summary.json/md`——**未交**。这是论文一最关键的缺失结果（null 配置可查假阳性、corr_sign 配置可查 §7.2 的漂移问题在下游的表现）。
- **`run_k_selection.py`**：K=1..6 的 GMM 在训练观测上拟合，比较 BIC（在 train 上计）、val 平均对数似然、val 池化观测的 ΔR 与 ΔR−H；脚本 caveats 自述"池化观测未建模窗内依赖、ΔR−H 只是候选非已证规则"，纪律合格。注意两处口径漂移：此处 `reg_covar=1e-5, n_init=2, max_iter=300` 与 Version B 的 `1e-6, n_init=5`（默认 max_iter）不一致，跨脚本比较时须注明。另 ΔR 随 K 增大有单调上升的结构性倾向（更细划分的加权子速率不增、ΔR 不减），若结果显示 ΔR 规则总选 K=6，不构成意外、也不构成对 ΔR 的证伪——是该准则的已知性质，论文引用 k 选择结果时须讨论。产出 `k_selection.json/md`——**未交**。
- **`sample_size_curves.py`**：corr 与 corr_sign 两任务、5 种子（200–204）、窗长嵌套前缀 n∈{20,50,100,200,500}，A/B 双版本分类 + 对总体真值的估计误差（p/R/pR 的 RMSE 与 bias）。B 版的 GMM 组分对齐（`align_gmm_to_true`）只用**训练**观测的 Hungarian 匹配，结果仅用于估计误差对齐、不进分类器输入（特征的列序由分类器在 train 上学习），无标签泄漏。产出 `sample_size_curves.json/md`——**未交**。注意该脚本的估计误差同样把池化 bias 与方差混在一起报告，与 high-dim 的讨论（§7.3）同理，解读时须分开。
- **`diagnose_corr_sign.py`**：直接对比中心化/未中心化速率的总体值与逐窗经验值（用 true 组分标签，全窗诊断），正是为了回答"为何未中心化 leaf rate 能测 corr_sign"。脚本设计与 §3.2 的公式论证一致。产出 `corr_sign_diagnostics.json/md`——**未交**。
- **`run_experiments.py`（paper1）**：仅串联 easy+corr 数据生成与 `run_baselines`；control 数据须先手动跑 `make_control_windows.py`（run_baselines 本身会扫描三个组目录）。流程上的小不一致，记录在案。

至此论文一代码侧缺口只剩三项：`shared/coding_rate.py` 独立文件、上述全部结果数值、multiseed 之外的重复维度设置说明（如有）。代码协议层面的审计已覆盖论文一全部已交脚本。

## 9. 第五批材料审计：全部结果数值到齐（2026-12-24，`results.zip` + `shared.zip`）

本批补齐此前列出的全部缺失数值，并闭合 `shared/coding_rate.py` 缺口。重复项哈希核验：`generate_data.py`、`metrics.py`、`data_manifest.json`、已到齐的三组结果、旧 PDF 审计包与嵌套 `paper2_static_audit_bundle.zip` 均逐字节一致，无漂移。已落位 `zentropy_project/results/paper1/`（含 `easy_v1/`、`corr_v1/`、`control_v1/`、`archive_first_run/` 子目录）与 `zentropy_project/shared/`。仍缺依赖版本锁定（Q4）与参数选择记录（Q5）；本批所有已看种子此后均为探索性证据，确认性结论需要新种子。

- **`shared/coding_rate.py`**：未中心化二阶矩 + `0.5*logdet(I + (d/eps^2) M)`，与 PDF 逐字文本一致（§2 的公式与实现 now 以独立文件为准）。`results/coding_rate_checks.json`：8 项断言全过（零数据速率 0、正交不变差 1.8e-15、ε 单调、整数权重=复制、单组 Δ=0 等）；ε=0.5 速率与 2 倍尺度速率相等（13.7937）是 `d/eps^2` 尺度等价的解析恒等式，数值吻合。
- **`multiseed_summary.json`（10 数据种子 100–109 × 5 配置 × A/B）已验**：逐种子 `values` 数组复算 mean/std 与存储值最大差为 0；`stats`/`cov_full`/`whole_rate` 的 A/B 逐种子值完全相同（与定义一致）。关键结果（test ACC，10 种子）：
  - `prob_new`/`prob_corner`：prob、zentropy_vector、zentropy_decomposed、stats 均为 1.000（全部种子），scalar 分别 0.486/0.495（机会水平），leaf_rates 0.881/0.944。**标量 Z 在这两类任务上丢失信息的结论获得 10 种子 empirical 支持**（此前仅总体分析）。
  - `corr_rho0.6`：`prob_group_cov`（F6，148 维，强基线）A/B = 0.948/0.945 碾压其余一切；编码率类特征最高 prob_weighted_entropy_Z 仅 0.591/0.610；B 版 prob_group_cov − prob_plus_rates 配对差 +0.338，95% CI [0.299, 0.377]，10/10 胜。decomposed 0.547/0.543。
  - `corr_sign_rho0.6`：F6 = 0.993/0.990 同样碾压（配对差 +0.253，CI [0.229, 0.276]，10/10）。**Version B 的 prob 单独达 0.717，显著高于 Version A（真组分）的 0.493，配对差 +0.223，CI [0.184, 0.263]，10/10**；leaf_rates 则相反（A 0.741 > B 0.642，差 −0.099，CI [−0.115, −0.083]）；decomposed B 0.687 > A 0.622（+0.065，CI [0.026, 0.104]）也含此泄漏成分。机制由 `gmm_responsibility_shift` 诊断证实：同一真组分在两状态下对"错误"GMM 组分的平均责任度系统性不同（A1→GMM2：0.112 vs 0.052；A2→GMM0：0.050 vs 0.111），即部署版特征利用的是**责任度漂移（状态依赖的软分配变化）**——GMM 在分布失配时对同一真实组分给出随状态变化的软责任度，这不是通常意义上的数据/标签泄漏。含义限于：Version B 的责任度不能解释为真实组分占比的估计，B>A 不表明概率估计更准。论文叙事必须披露这一区别。
  - `null`：全部 13 特征组均值 ∈ [0.484, 0.528]；在所测 null 条件与 10 个种子下，没有观察到系统性高于机会水平的判别（对 0.5 的单样本 t 最大 |t|=2.02，entropy B 版，低于 t₉ 临界值 2.262，未校正多重性）。本实验未预设显著性阈值、未统计正式拒绝比例，故不构成假阳性率检验。熵类特征的轻微正偏（t≈1.7–2.0）仅作探索性记录。
  - GMM 组分恢复（test 窗，诊断量）：ARI prob_new 0.908、corr 0.838、corr_sign 0.849、prob_corner 0.992、null 0.906。
- **`k_selection`（prob 任务，种子 100–104，池化观测口径）**：BIC 与 val 平均loglik 均 5/5 选真值 K=4；**ΔR 规则 5/5 选 K=6**（ΔR 随 K 单调增：种子100 为 0→0.234(K=4)→0.246(K=6)）；**ΔR−H 规则 5/5 选 K=1**（各 K 处 ΔR−H≤0，而 K=1 时 ΔR−H=0 按构造，规则退化）。限定表述：在 prob 任务、K=1…6、当前 GMM 参数与池化观测口径下，BIC/val_loglik 5/5 选中 K=4，而两个 ΔR 规则分别选到 K=6 与 K=1——支持它们在该设置下不适合作为可靠选 K 规则，不作一般性定理。引用须注池化观测把窗内相关当独立（有效样本量被高估），但选择方向不受此影响。
- **`sample_size_curves`（corr/corr_sign，5 种子，n=20..500）**：F6 在全部 n、两任务、两版本上均占优（corr A：0.708→0.998；corr_sign A：0.880→1.000），编码率特征随 n 改善但始终落后。估计误差分离后结论清晰：**Version A 的 R_bias 的经验关系 ≈ −21/n**（针对该估计量、corr/corr_sign 两族、n=20..500 嵌套前缀设计、5 种子拟合；bias×n 在 −20.5..−21.8；各 n 非独立重复，无一般推导，不作普遍规律），bias² 占 RMSE² 的份额由 n=20 的 80% 降至 n=500 的 19%；p_bias≈0；Version B 的 RMSE 略低于 A（软责任收缩）但 bias 同量级。池化 bias/variance 混杂的问题在本设计中已可分离，解读 high-dim 实验时应类推使用。
- **`corr_sign_diagnostics`**：理论值复现 §3.2 公式（A1 未中心化速率两状态同为 5.056335，中心化全同 3.241856；A2 未中心化 4.297158 vs 4.565687）。逐窗经验均值有向下 plug-in 偏差（中心化约 2.95 vs 理论 3.24），但状态差序保持（A2 未中心化经验差 0.238 vs 理论 0.269；A1 经验差 0.013≈0）。第 7.2 节的漂移解释得到直接数值支持。
- **单次运行文件**（`easy_v1/`、`corr_v1/`、`control_v1/` 的 `paper1_windows_*.json`、聚合 `all_results_summary.json`/`summary.md`、`archive_first_run/`）：均为单划分结果（test 120 窗），`seed` 字段记录不一致（null/100/101），已被 multiseed 覆盖，状态记为 exploratory single-run / archive，不得再引用为证据。`feature_definitions.json` 再次确认仅 F6 在 val 上调 C 的不对称性（论文须披露）。

## 10. 措辞收紧与旧缺口逐项复核（2026-12-24，复核意见落实）

应外部复核意见修订 §9 表述，并对先前悬置的旧问题逐项给出文件级证据。撤回"审计已闭合 / 只剩两项缺口"的说法（见基线 §10）。

**措辞收紧（§9 已同步修改）**：①"责任度泄漏"→"责任度漂移（状态依赖的软分配变化）"，且注明不是数据/标签泄漏、Version B 责任度不得解释为真实组分占比；②K 选择结论限定到 prob 任务、K=1…6、当前参数与池化口径，不作一般性定理；③null 改为"在所测条件与 10 种子下未观察到系统性高于机会水平的判别"，未预设阈值、不作正式假阳性率检验；④`R_bias≈−21/n` 限定为该估计量/两数据族/n=20..500 嵌套设计下的经验关系（各 n 非独立重复）。

**Version B 的 GMM 拟合脚本（此前质疑项，已核）**：脚本在仓库内 `zentropy_project/paper1/run_baselines.py`（第四批 zip 落位，非本批）。`fit_gmm_representations`（L88–108）：`X_train = X[train_idx].reshape(-1, d)`，原始尺度拟合（代码注释 L91–94 说明不用观测级标准化是因掩盖信号维的局部最优问题）；`GaussianMixture(n_components=4, covariance_type="full", random_state=seed, reg_covar=1e-6, n_init=5)`，其余为 sklearn 默认（max_iter=100 等），须依赖锁定才可逐位复现。`run_multiseed.py:72` 以 `seed=0` 调用（只变数据种子、划分种子=数据种子%100，L67）。分类器侧 scaler 只在 train 拟合。结论：训练窗拟合、参数记录均可核实；跨版本可复现性仍待依赖锁定。

**high-dim 主脚本（已核）**：`paper1/high_dim_go_no_go.py`。估计器 sample / LedoitWolf / OAS / lowrank（rank-2 PPCA 式 `_lowrank_cov`，L111–132）；分类器 `StandardScaler`(train) + `LogisticRegression(max_iter=2000, random_state=0)`（`line_features`）。用真组分标签（config `group_labels: true generating groups (oracle diagnostic)`），属 Version A 诊断。**Fallback 触发与计数**：窗内某组分计数 m=1 时，lw/oas/lowrank 的该组速率回退取 sample 速率并计数（L171–173）；m=0 跳过（速率记 0、pR=0，不计数）；sample 本身在 m=1 有定义故计数恒 0。分母为每种子×每 n 的 600 窗×4 组=2400；实测计数 n=20 为 45–57（约 1.9%–2.4%），n≥50 为 0。JSON 字段名 `fallback_rates` 存的实为计数（命名瑕疵）。

**low-rank 存储计数调和（此前 MD≈780 与 JSON 1288 冲突，现解决）**：JSON 公式 `4*(D + 2*2*D + 2)`（D=64）=1288，其中 `2*2*D=256` 把基向量 `V`（D×r=128 floats/组）重复计数了一次。忠实计数应为每组：均值 64 + 基 128 + top-2 特征值 2 + 噪声方差 1 = 195，×4 组 = **780 floats**（float32 下 3.1 KB），与 MD 的 ~780 一致；**引用时用 780，JSON 的 1288 为公式错误，不得引用**。`full_group_cov_floats=8320`=4×64×65/2 为对称打包协方差、不含组均值（加入均值 4×64=256 应为 8576）。另须注意四种估计器的紧凑摘要均为 9 floats，存储对比针对的是形成标量摘要之前的中间表示，不是最终存储。

**区间算法与多重比较（更正）**：多个结果 JSON 存储的配对 CI 由脚本以 1.96·SE 生成（如 high_dim 脚本 L325–332），n=5/10/20 时偏窄；文档中可引用的区间一律以逐种子值复算的 t 区间为准。high-dim（9 个比较=3 个 n×3 个估计器）复算：t₄ 未校正区间在 n≥50 时 LW/OAS 排除 0；Bonferroni（9 重，t₄ 临界 5.437）后仅 n=100 仍排除 0（LW [−0.565,−0.081]、OAS [−0.573,−0.083]），n=50 不排除（[−0.329,+0.036]、[−0.344,+0.001]）→ **n=50 的 LW/OAS 优势只能作探索性、未校正表述**；n=20 无显著差异。lowrank 与 sample 在所有 n 均不显著（亦未作等价检验，不宣称等价）。

**划分清单（paper1 侧）**：`data_manifest.json` 只描述已落盘 npz 数据集的划分（paper1 窗口 360/120/120 窗级分层），不覆盖在线生成脚本。逐结果口径：单次运行 windows 文件用 npz 内 train/val/test_idx（360/120/120）；multiseed/sample_size_curves/high_dim 在线生成 + `make_splits`（60/20/20 窗级、seed=数据种子%100）；k_selection 用同一划分的池化 train/val 观测、test 不用。manifest 与后期脚本不一致之处即"manifest=存档数据口径、脚本=在线口径"，引用结果时以本清单为准。
