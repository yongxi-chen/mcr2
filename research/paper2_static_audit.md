# 论文二静态审计表（第一轮，只读）

- **审计对象**：`paper2_static_audit_packet.pdf`（47 页）第 1–22 页逐字代码 + 第 22–23 页结果 md + 第 23–47 页 JSON 关键字段。PDF 无嵌入附件；正文称"raw JSON files are included in the bundle"，但本次上传仅有 PDF 本身，**原始 JSON 未随附**，凡需逐运行核对处均标"待补原始 JSON"。
- **审计方式**：静态阅读，未运行代码、未复跑实验。页码指 PDF 页序。
- **包内代码文件**：`shared/coding_rate.py`（p1–2）、`paper2/hierarchical_model.py`（p2–3）、`paper2/root_soft_learning.py`（p4–7，5-seed 版）、`paper2/direct_q_diagnostic.py`（p7–10）、`paper2/hybrid_root_model.py`（p10–13）、`paper2/root_soft_learning_20seeds.py`（p13–16）、`paper2/gate_diagnostics.py`（p16–22）。
- **包内缺失的关键文件**：`shared/generate_data.py`（`make_shared_subspace_dataset`，全部实验的数据生成入口）、`shared/metrics.py`（`cluster_accuracy`）。缺失后果见 §8。

## 1. 实验谱系与数据访问方式（先分清，再谈结论）

包内共有 5 个实验脚本，全部跑在同一合成家族上：`make_shared_subspace_dataset(noise=0.1, n_per_class=500, d=6, seed=...)`，即总样本约 2000、4 个细叶（fine）×500、两级粗层（coarse A/B）。"identifiable shared-subspace"只是配置文件中的字符串标签，生成器代码缺失，子空间维数、重叠方式、各叶均值是否为零、尺度等**无法从本包审计**。

| 脚本（数据种子） | 划分 | 学什么/在哪优化 | 推断方式 | 选择依据 | 定位 |
|---|---|---|---|---|---|
| `root_soft_learning.py`（0–4） | 60% train / 20% val / 20% test（p5） | soft gate 在 train 上训 `-ΔR+质量惩罚` | 归纳（门控网络） | val 置换分数，10 初始化选 1 | 探索；无 val_evaluate 隔离，test 已被查看 |
| `root_soft_learning_20seeds.py`（0–19） | 60/10/10/20 四分（p14） | 同上；基线含 GMM raw/product、KMeans | 归纳 | val_select 分数 | 探索（种子 0–4 与上一脚本重叠，非独立确证） |
| `gate_diagnostics.py`（0–4） | 60/10/10/20 | 门控表达梯度（linear→quadratic→MLP）+ oracle 父节点误差分解 | 归纳 | val_select 分数 | 探索性诊断 |
| `direct_q_diagnostic.py`（0–4） | 只取 **test split** 400 样本（p8–9） | 直接优化责任矩阵 Q 的 logits（无参数化门控） | **transductive**（在被评估样本上拟合） | 无选择（10 随机初始化全报告 + 1 个 oracle 初始化） | 优化行为诊断，**不是可部署模型** |
| `hybrid_root_model.py`（0–4） | 60/10/10/20 | train 上交替优化：M 步闭式 + Adam 优化 Q logits（目标含 `-βΔR`） | 训练时 Q 自由优化（train 内 transductive），**val/test 却用普通 GMM 后验** `softmax(log_prob_with_params(...))`（p12） | val_select 的 hybrid 目标值（但该值在 val/test 上是用 GMM 后验计算的，见 §3） | "编码率正则训练 + GMM 后验推断"这一具体流程 |

**跨脚本共用同一批数据种子（0–4 出在 4 个脚本中重复出现）**，故脚本间结果互相不构成独立证据；配对比较（同种子内方法差）才有意义。

## 2. 目标函数审计

### 2.1 编码率 ΔR：定义、恒正性与置换分数的含义上限

代码（`shared/coding_rate.py`，p1–2）：

```
M = Σ_i w_i z_i z_iᵀ / Σ_i w_i                      # 未中心化二阶矩
R_eps(M) = 0.5 * logdet(I + (d/eps²) * M),  eps=1.0, d=6 ⇒ 因子 6
ΔR = R(M_parent) − Σ_k p_k R(M_k),  p_k 为子节点质量
```

数学事实（本包定义下可证，须写入论文理论部分并注明假设）：

- 当责任度行和为 1 时，有 `M_parent = Σ_k p_k M_k`（代码的加权方式满足此恒等式）；`R(·)` 在 PSD 锥上为凹函数（`logdet` 凹 + 线性复合），故 **ΔR ≥ 0 对任何划分恒成立**，且 ΔR=0（在严格凹性下）当且仅当各子节点二阶矩相等。
- 因此"ΔR>0 ⇒ 分裂有效/可停止"是假命题：随机划分也会有 ΔR>0（由抽样涨落产生）。包内代码没有用 ΔR>0 做停止规则（未见递归停止实现在这些脚本中被调用），此点无违规，但论文行文不得暗示该逻辑。
- 置换分数 `score = ΔR − q95(ΔR_perm)`（100 次置换打乱责任度行序，p5、p14–15、p18）：它检验的是"x 与责任度的关联是否强于置换零分布"，**不是语义正确性**。原因有二：(a) 任何与二阶矩结构相关的划分（包括语义错误、但几何上会显著改变子二阶矩的划分）都可获得大 score；(b) 包内结果已显示 score 在 oracle/GMM/soft 三者间几乎同值（§7），即该分数对"好划分之间谁更好"无分辨力。
- 代码边角：`weighted_split_gain` 在某子节点质量 ≤1e-12 时将该子速率置 0 并按 0 加权贡献（p2），退化划分可人为放大 ΔR。训练中有质量惩罚兜底，但评估退化解时须注意此定义。

### 2.2 未中心化二阶矩 vs GMM 的中心化协方差（解释必须收窄）

`M = Cov + μμᵀ`（加权时为加权均值与加权协方差分解）。故 ΔR 同时奖励**均值分离**与**协方差/子空间差异**，不能无条件解释为"纯子空间谱差异"。而 hybrid 的似然项用的是中心化协方差（M 步，p11）。**第二批材料已解决本包数据的问题**：`make_shared_subspace_dataset`（noise=0.1 调用）各叶由零均值高斯系数 + 各向同性噪声构成，总体均值恒为零，故在本数据族上未中心化二阶矩即总体协方差，两种几何一致（见补充 §10.1）。但同文件中的另一生成器 `make_hierarchical_dataset`（difficulty 版）各叶均值非零——若后续实验切换到该族，此节的限定重新生效，论文须逐数据族声明。

### 2.3 参数 β、ε、τ 的实际尺度

- `EPS=1.0` 在全部脚本中固定，**包内无 ε 敏感性实验**。注意 ε 与数据整体尺度等价：`X→sX` 等价于 `eps→eps/s`。结论对 ε 的稳健性未检。
- hybrid：`BETAS=[0.0, 0.1, 1.0]`，`TAU=1.0` 固定（τ 为变分熵项系数 `τ·q·log q`，p11）。β=1 时 `β·ΔR≈0.79`，与 `L_fit≈1.63` 同量级——**β=1 不是小正则，而是与似然项等量级的目标项**。这意味着"β 大到该量级仍未改变测试划分"本身是有信息量的现象（要么 ΔR 对 Q 的梯度在 GMM 解附近近似与似然梯度共线/很小，要么内层 Adam 步数不足以移动 Q），但现有日志无法区分两者（§4）。τ（温度）在全部已交脚本中从未变化，熵项对责任度尖锐度的影响未检。
- soft gate：损失 `−ΔR + 10·Σ_k relu(0.1−p_k)²`（p5）。解处质量约 0.48–0.49，惩罚未激活；训练早期的惩罚梯度量级未记录。

### 2.4 hybrid 训练目标与测试时分配不一致（本包最重要的方法学问题）

- 训练（β>0）：`loss = L_fit(Q,θ) − β·ΔR(Q) + 10·惩罚`，对 Q 的 logits 用 Adam（内层 30 步）交替 M 步，共 30 外层（p11）。
- 测试/验证分配：`q = softmax(log_prob_with_params(X_new, params))`，即**纯 GMM 后验，ΔR 项在新数据上从未被优化**（p12）。模型因此应准确描述为"编码率正则化训练参数、GMM 后验负责推断"。
- 连带问题：用于选初始化的 `val_select objective` 也是在 GMM 后验 q 上按 hybrid 公式计算的（`objective_and_metrics`，p11–12），即"用测试时规则的分数选在训练时规则下训出的模型"。该选择规则本身可用，但必须在论文中写明，且跨 β 的 objective 数值**不可比**（定义随 β 变）：结果表里 val 目标随 β 增大而下降（1.63→0.83）只是 `−βΔR` 的算术结果，不是拟合改善。
- 推论边界：现有结果只能否定"该训练—预测流程中 β 的增量"。不能概括为"编码率在测试分配时不起作用"（测试时根本没测试这种用法；该用法即 direct-Q 的 transductive 设定，需另行按 transductive 协议评估）。

## 3. β=0 与 sklearn GMM 不是严格匹配的基线（代码注释与实现不符）

`hybrid_root_model.py` 文件头注释称 β=0 为 "exact EM (matches GMM baseline)"（p10），但实现上至少三处不同：

| 维度 | hybrid β=0 分支（`fit_em`，p11） | hybrid β>0 分支 | sklearn GMM 基线（p12 等处） |
|---|---|---|---|
| 协方差正则 | `REG_COVAR=1e-4` 的 ridge（M 步 `C+1e-4·I`） | 同左 | `reg_covar=1e-6` |
| 质量惩罚 | **不含**（纯 `softmax(logπ+logN)` 的 E 步） | 含 `10·惩罚` | 不含 |
| 优化细节 | 自写 EM，100 次上限，`max|ΔQ|<1e-7` 停 | Adam 固定步数（见 §4） | 未显式指定 `tol/max_iter/init_params`，用 sklearn 默认（版本相关，须记录实际生效值） |
| 初始化 | `init_map` 三选一{random0, random1, gmm_init}，其中 gmm_init 直接取 sklearn GMM 后验 | 同左 | `n_init=5, random_state=0`，默认 `init_params='kmeans'`（sklearn 1.x 默认，须以所用版本为准核实） |

另：对 β>0 的三个初始化中，gmm_init 已站在基线解上，存在"起点优势"；结果汇总里被选中的初始化身份需逐种子从原始 JSON 核对（包内 md 未报）。

**审计判断**：β=0 与 β>0 不是"同一目标仅 β 不同"的对照（惩罚路径与优化器都不同），β=0 与 sklearn GMM 也不是同实现对照。公平重做前（见 `optimization_audit_plan.md` D1），"编码率无增量"只能作为该流程内的探索性观察。

## 4. 优化可靠性：现有日志不足以判断

包内结论性日志（p1 自述）准确：**没有任何脚本保存完整损失曲线或梯度范数**。具体缺口：

- **soft gate**（p5、p17–18）：固定 400 步 Adam（lr=0.02），无早停、无收敛判据；只存最终指标。无法判断是收敛到目标的不好解、还是根本没优化够、还是可训练表达不足。
- **hybrid**（p11）：外层 30 × 内层 30 步 Adam（lr=0.05），优化器每外层重启；M 步加 ridge。Adam 固定步数更新不保证所写目标逐轮下降；Q 目标（固定 θ 时）本身非凸（`L_fit` 在 Q 中凸、`−βΔR` 非凸），故 generalized EM 的单调性无保证。包内未存每轮目标值，单调性无从核查。
- **direct-Q**（p8）：存了每运行的 `loss_initial/loss_final/frac_steps_nonincreasing`（JSON），但 md 汇总未聚合报告它们（oracle-init 运行甚至没存 frac）；轨迹未存。
- **有限差分检查**（p9）：在 80 个样本、随机初始化点抽查 6 个坐标，最大误差 5.68e-11。这只证明"该抽查点的自动微分梯度与目标实现自洽"，**不证明收敛 reached、也不证明找到好解**。
- 多初始化一致性是已有日志中少有的优化侧证据：gate 诊断存了初始化间两两 ARI（quadratic 0.965±0.017、MLP 0.948±0.090、linear_raw 0.307±0.094，p23）。即 quadratic/MLP 门控各初始化收敛到的划分高度一致，但与 GMM 的一致性只有 0.92–0.93——**一致地收敛到与 GMM 不同的划分**。这类证据指向"目标/表达问题"而非"随机没优化好"，但仍需在训练集上直接比较各方法达到的训练目标值才能定案（训练目标值包内未跨方法统一报告）。

关于"坡度大易找最优"：本包未报告任何梯度范数。后续审计须按项报告 `‖grad L_fit‖`、`‖grad βΔR‖`、`‖grad 惩罚‖` 及方向余弦（计划见 `optimization_audit_plan.md`）。梯度大可能源于损失缩放或伴随震荡/病态；梯度小可能已收敛或困平坦区——单看幅度不作判断。

## 5. 表达能力：门控梯度实验支持"边界须为二次"，但表达不是唯一瓶颈

`gate_diagnostics.py`（p16–22，5 种子）给出清晰的表达梯度（测试粗层 ARI，均值±std）：

| 方法 | 测试 ARI | 备注 |
|---|---:|---|
| linear_raw（线性门控于 x） | 0.108±0.017 | 表达不足：决策边界须为 x 的二次函数（划分由二阶矩定义） |
| quadratic_linear（线性门控于 `vech(xxᵀ)`） | 0.899±0.045 | 表达对齐问题结构后大幅恢复 |
| mlp_product（MLP 于乘积特征） | 0.916±0.036 | 比线性二次再 +0.017，仍低于 GMM |
| gmm2_raw（满协方差 GMM 于 x，后验以 softmax 二次形式给出） | 0.958±0.013 | 二次边界的似然训练版本 |
| gmm2_product（GMM 于标准化乘积特征） | 0.951±0.017 | — |

要点：(a) GMM 后验本身是二次判别，基线天然站在对的函数类里；(b) 即便函数类对齐，优化 −ΔR 的门控（0.899–0.916）仍比优化似然的 GMM（0.958）低约 0.04–0.06——差距在"函数类已对齐"之后依然存在，指向目标项差异（或其优化），这正是后续判别诊断要拆开的；(c) 误差分解（p20–23）：oracle 父节点 vs GMM 预测父节点对细层 ARI 的影响，GMM 子学习器 +0.020 [0.011, 0.030]、soft 子学习器 +0.012 [−0.001, 0.025]；而子学习器本身差距巨大（oracle 父节点下 GMM 子 0.861±0.030 vs soft 子 0.652±0.033）。**细层失败主要在子节点 soft 门控，不在根节点划分**——无论根对错，soft 子节点都学不好。注意 soft 子节点只有 3 个初始化、样本量减半，须谨慎。

## 6. 评估协议审计

### 6.1 划分：stratify=fine 的披露与局限

全部脚本用 `train_test_split(..., stratify=fine)` 按真实细叶标签分层（p5、p14、p18 等）。标签未进入训练与选择（代码可核），但：

- 这是"借助真实细层标签平衡各划分"，论文必须披露；
- 合成 iid 数据上分层无泄漏风险，但迁移到真实数据时，按标签分层≠按独立来源（患者/供体/批次）划分——真实数据必须先按来源分组，同源样本不得跨集合；
- 5-seed 版 `root_soft_learning.py` 只有 train/val/test 三分，val 兼选择与诊断；20-seed 版、hybrid、gate 诊断已改四分（train/val_select/val_evaluate/test），此改进应保留。

### 6.2 direct-Q 的定位（transductive 诊断，含 oracle 初始化泄漏点）

- 在 test 输入上直接优化 Q：未用测试标签训练（随机初始化运行），故不是标签泄漏，但**是对测试输入的拟合**，不能当 held-out 泛化证据；只能作"目标函数在无门控约束时能选出什么划分"的诊断。
- 其中 oracle-init 运行用测试标签 `c_te` 构造初始化 logits（p9）：这是 oracle 诊断点，须单独标注；其价值在于观察"从正确划分出发，优化是否漂移"（结果见 §7）。
- 随机初始化种子流：`rng` 先供梯度检查、再供 10 个随机初始化（p9），确定性可复现，但耦合记录在案即可。

### 6.3 置换分数的Monte Carlo噪声与选择有效性

- 置换次数 100，q95 由 100 个零分布样本的 95% 分位估计，MC 噪声粗；方法间 score 差 ~0.001（§7）远在该噪声量级内。
- 20-seed 版各方法共用 `seed=0` 的置换序列（同一种法调用 `eval_partition(seed=0)`）；gate 诊断改用按划分预生成、跨方法共享的置换集（p18，seed 0/1/2）——后者配对设计更好，应统一采用并在确认性实验中提高置换次数（≥1000）并报告 MC 误差。
- val_select 分数对初始化的实际选择能力（诊断性）：门控内 score–ARI Spearman 约为 0（linear 0.12±0.35、quadratic −0.19±0.53、MLP −0.00±0.53，n=10 初始化/种子，p23）；pooled 0.71±0.17 由方法间差异驱动（辛普森式假象），不可引用为"分数能选初始化"。即现有选择规则在"好候选之间"基本无分辨力，与 §7 的 score 并列现象互证。

### 6.4 预处理公平性小疵

- GMM/soft 门控的乘积特征经 train 集拟合的标准化（soft 用手工 mean/std、GMM 用 `StandardScaler`，均 train 拟合 ✓）；但 KMeans-product 在**未标准化**乘积特征上拟合（p5–6、p15），受特征尺度支配，与其他方法不在同一起跑线——该基线结论（ARI 0.048）不可直接引用为"KMeans 在乘积空间不行"。
- GMM raw 在未标准化 x 上拟合（数据无尺度问题时可接受，但须声明）；soft gate 的 ΔR 一律在原始 x 上计算，与门控输入的标准化无关，须在方法节写明。
- ΔR 计算在 float64 下进行（torch `.double()` / numpy float），精度记录 ✓。OMP 线程环境注记在 p1（`OMP_NUM_THREADS=1`），确认性运行须保留记录。

## 7. 结果复述（全部为探索性，不得升级为确认性结论）

### 7.1 direct-Q（test 批，5 种子 ×10 随机初始化，p22）

每种子：oracle ΔR≈0.76–0.86；随机初始化中 max ΔR ≥ oracle 的种子 3/5；maxΔR 对应的 ARI 为 0.837–0.951；ARI>0.95 的运行仅 5/50；ΔR–ARI 的 Spearman 每种子 0.78–0.98（在随机解之间 ΔR 确有排序力）；**oracle 初始化出发后平均漂移至 ARI 0.920±0.048，同时 ΔR 反升至 0.8225±0.036**。

审计解读（原始 JSON 已补交并复核，见 §11）：在该 test 批上存在与 oracle 的 ΔR 相差 ~0.001–0.005、ARI 却低 0.05–0.16 的划分；全部随机运行的 loss 单调不增（`frac_steps_nonincreasing=1.0`，逐运行核对），oracle 初始化运行的 loss 确实下降 0.073–0.083 后抵达 ΔR 略高于硬 oracle（+0.0004~+0.0048）而 ARI=0.84–0.95 的解——即目标偏好非 oracle 划分这一点已由落盘数值证实（transductive、单数据族）。但**错误点的几何位置（是否边界样本、是否集中在某叶之间）无从核查**：脚本返回的 Q/`final_logits` 未写入 JSON，JSON 只存聚合指标。故"边界扰动"目前是待验证解释（见 §10.1 的双层次表述须同样降级），不得写成已证实。同时 ΔR 在随机解间的相关性说明它不是无信息：它能区分"明显错误"与"接近正确"，无力于"正确 vs 近似等价错误"。

### 7.2 hybrid（5 种子，p22–23）

GMM 基线测试 ARI 0.9584±0.0128；hybrid β∈{0, 0.1, 1.0} 测试 ARI/NMI/val_evaluate ΔR 与 GMM **逐位相同**（0.9584±0.0128 / 0.9188 / 0.7872）。即入选模型的测试时后验划分对 β 不变。结合 §2.4、§3：这既不能证明 β 对训练目标无影响（train 的 Q 与 params 可能变了但被选模型与测试规则抹平），也不能证明优化失败。需要逐运行的 train 指标（原始 JSON 有存，md 未报）+ §4 的分项梯度。

### 7.3 root soft gate vs GMM（20 种子，p23）

- 测试 ARI：soft 0.9338±0.0370，GMM raw 0.9579±0.0200，GMM product 0.9526±0.0227，oracle 1.0。
- 配对差（同种子）：soft−GMMraw = −0.0241，95% CI [−0.0386, −0.0097]，soft 胜 4/20；soft−GMMprod = −0.0188，[−0.0321, −0.0054]，胜 5/20（CI 由 `1.96·sd/√n` 正态近似算得，见 §7.5）。
- val_evaluate score 差 soft−GMMraw = −0.0003±0.0031，实质并列；而各方法 val_evaluate score：oracle 0.7383、GMMraw 0.7391、GMMprod/soft 0.7387——**oracle 与基线、与 soft 的 score 在置换噪声内不可区分**，选择分数对语义优劣无分辨力（与 6.3 互证）。

### 7.4 gate 诊断与误差分解（5 种子，p23）

见 §5 表。初始化一致性：quadratic/MLP 门控各初始化间 ARI 0.948–0.965（稳定收敛到相似划分），但与 GMM 一致性仅 0.916–0.929。根错误成本对 GMM 子学习器 +0.0204 [0.0108, 0.0301]，soft 子学习器 +0.0117 [−0.0012, 0.0246]。

### 7.5 统计报告注记

- 20-seed 与 gate 诊断的配对 CI 用 z=1.96 而非 t₁₉（=2.093），区间约窄 7%；探索阶段可接受，确认性实验须改为 t 区间或按数据种子 bootstrap，并以独立数据种子为重复单位。
- 包内存负对照（对称不可辨识数据族）结果：**本包未包含**（全部为 identifiable 数据）；摘要所述负对照证据待补材料后另行审计。

## 8. 缺失材料与待作者确认（阻塞后续判断）

| 编号 | 材料/问题 | 为何阻塞 |
|---|---|---|
| Q1 | ~~`shared/generate_data.py`~~ **已补交并审毕**（2026-12-24 第二批）：shared 子空间维数/重叠、各叶均值（零）、噪声模型与 symmetric 对照族定义见补充 §10.1–10.2；负对照的**结果**仍缺（§8-Q7） | 决定 ΔR 的几何解释（§2.2，已按数据族收窄）、"identifiable"是否名副其实（已解析核实，见 §10.1） |
| Q2 | 论文二原始 JSON：`direct_q`、`hybrid_root_model` **已补交**（第三批，复核见 §11）；`root_soft_learning_20seeds`、`gate_diagnostics` 仍未交（只有 PDF 摘录） | 逐运行核对 loss 下降、入选初始化身份、train 指标；soft-gate 两项仍只能用 md 汇总定性 |
| Q3 | ~~`shared/metrics.py`~~ **已补交并审毕**：`cluster_accuracy` 为 Hungarian 最优匹配准确率，标准实现（补充 §10.3） | direct-Q 的 acc 指标口径（已销账） |
| Q4 | 生成器/实验代码的版本标识（git 哈希或快照日期）、依赖锁定（scipy 版本等；包内仅记 numpy 2.4.6 / sklearn 1.9.1 / torch 2.15.0 / Python 3.11） | 可复现性；GMM 默认参数随版本变 |
| Q5 | EPS=1、steps/lr、BETAS、30×30 内外层等**是如何定下的**：是否曾看 test 结果调过这些值？ | 决定现有 test 结果的探索性边界与确认性实验设计 |
| Q6 | hybrid 的预期最终推断模式：归纳式后验（现行）还是允许 transductive 批内优化（须给基线同等批访问）？ | 决定主张写法与下一步实验协议（见计划 D1 的两种分支） |
| Q7 | 负对照（对称族 `make_subspace_dataset` 8-D 正交子空间）生成器**已补交**（补充 §10.2 给出其总体不可辨识性解析），但该族的**实验结果**仍未提供（PDF 全部为 identifiable 6-D）；`hierarchical_model.py` 的 recursive KMeans 原型是否计划进论文仍待确认（目前未被这 4 个脚本引用） | 决定故事支柱是否齐备 |

## 9. 第一轮审计结论（分层表述）

**数学层（可直接写入论文，注明假设）**
1. 本定义下 ΔR≥0 恒成立、ΔR=0 的条件刻画（§2.1）；置换分数只测关联强度、不测语义。
2. ΔR 使用未中心化二阶矩，故同时含均值与协方差信息（§2.2）。

**实验发现层（探索性，单合成族、种子 0–19）**
1. ΔR 与语义在"明显错误 vs 接近正确"层面有关联（direct-Q 随机解间 ρ≈0.8–0.98；置换分数可把 linear_raw 的负分组别开），但在"正确 vs 近似等价"层面无分辨力（oracle/GMM/soft 的 score 并列；oracle-init 漂移）。
2. 当前 soft 门控在测试 ARI 上稳定低于 GMM 约 0.02–0.03（20 种子配对）；细层失败主要在子节点门控；问题根源是目标/优化/表达三者中哪一个，现有日志无法定案（§4、§5）。
3. hybrid 现行流程中，入选模型的测试划分对 β∈{0,0.1,1} 不变；因对照不严格匹配（§3）与训练—测试规则不一致（§2.4），此观察的归因未定。

**待检验解释层（主张卡，见 `claim_cards.md`）**
论文二是否能成立为算法贡献（编码率正则相对同组件 GMM 的稳定增益），须按 `optimization_audit_plan.md` 的判别诊断在**未被反复查看的确认性数据**上回答；若判别诊断显示目标本身近似等价无法区分，则贡献收敛为可辨识性刻画（理论 + 正/负对照构造），而不是继续堆调参。

---

## 10. 补充审计（2026-12-24 第二批材料：`generate_data.py`、`metrics.py`）

材料 sha256：`generate_data.py` 以 `343d0a326c61de60` 开头，`metrics.py` 以 `39bd3759d99b8413` 开头（完整哈希见 `paper1_audit_status.md` §1）。

### 10.1 `make_shared_subspace_dataset` 已审实：总体均值零、正确配对总体 ΔR 唯一最大

生成方式（d=6 强制，调用为 noise=0.1、每叶 500）：每叶取两个坐标轴的 N(0,1) 系数 + 全维 N(0,0.1) 噪声。A1=(e1,e2)，A2=(e1,e3)，B1=(e4,e5)，B2=(e4,e6)。**各叶总体均值恒为零**，未中心化二阶矩即总体协方差，§2.2 的均值混杂在本数据族上不成立（论文须写明该族的均值假设）。

解析总体量（ε=1，d=6，信号方差 1.01、噪声方差 0.01）：

| 量 | 值 |
|---|---|
| 任一叶 R | 2.071 |
| 正确粗层子节点 R（A={A1,A2} 或 B={B1,B2}，谱 1.01,0.505,0.505,0.01,0.01,0.01） | 2.466 |
| 交叉配对子节点 R（如 {A1,B1}，谱 0.505×4,0.01,0.01） | 2.861 |
| 父节点（全部四叶）R | 3.281 |
| **总体 ΔR（正确配对）** | **0.815** |
| **总体 ΔR（任一交叉配对）** | **0.421** |

即在叶对齐的配对层面，正确粗分组是 ΔR 的唯一（对称意义下）最大者，总体差距 0.395，远大于置换零分布尺度（q95 约 0.05–0.1）。与 §7.1 的 direct-Q 结果对照：其 maxΔR≈oracle 的解 ARI 为 0.84–0.95，与 oracle 只差 ΔR 约 0.001–0.005——这类解**不是**叶对齐的交叉配对（那类解的总体 ΔR 低 0.39）。至于它具体改动了哪些点（是否边界样本、集中在哪两叶之间），JSON 未存逐点分配，**标待验证**。**故不可辨识性边界须精确表述为两个层次**：(a) 叶对齐配对层面，shared 族可辨识（差距大，此层已解析证实）；(b) 逐点自由责任度层面，存在 ΔR 几乎等价、ARI 更低的解（数值已证实其存在，几何形态待逐点证据）。论文二若走 S2-B 主线，理论刻画应瞄准 (a) 的条件（子空间共享 → 子节点维数 3 vs 交叉 4 → 谱集中度差异）并量化 (b) 的邻域；混为一谈会高估或低估边界；把 (b) 的几何形态写成已证实的"边界扰动"则超出工件证据。

### 10.2 symmetric 8-D 负对照族：总体 ΔR 对全部配对恒等（解析）

`make_subspace_dataset`：四叶占正交平面 (e1,e2),(e3,e4),(e5,e6),(e7,e8)，d=8。任一配对的子节点谱均为 (0.505,0.505,0.505,0.505,0.01×4)，故正确配对与两种交叉配对的总体 ΔR **严格相等**（noise=0.1、ε=1、按 d=8 计算为 1.095）。机理：所有配对的子节点都是坐标置换意义下的同一谱；只依赖子二阶矩谱/logdet 的准则（ΔR、置换分数）原理上无法选出"正确"配对——该配对在此分布下仅是标签约定。注意这不等于说数据无结构（四叶本身可恢复），而是说**粗分组不可由谱准则辨识**；任何能在此族上"选对"配对的方法，必然用了坐标次序等任意约定（如 recursive KMeans 按首坐标中心排序、按叶索引配对），论文须把这类约定与真实证据分开。

### 10.3 `metrics.py` 已审实（Q3 销账）

`cluster_accuracy` = 混淆矩阵上的 Hungarian 最优匹配准确率，标准实现；`fit_label_mapping` 用训练集多数类拟合标签映射（与 manifest“train-fitted label mapping fixed for test”一致）。注记：`apply_label_mapping` 对训练中未出现的预测标签会 KeyError（训练两类俱在时实际不触发）；矩形混淆矩阵（簇数不等）时最优匹配仅覆盖较小一边，这些边界在本包 K=2 用法下不触发。PDF 脚本实际用 ARI/NMI，acc 仅 direct-Q 诊断用。

### 10.4 对 §9 结论的修正

- §9 数学层第 2 条收窄为：未中心化混杂在 **shared-subspace 族上不成立（均值零）**，在 hierarchical Gaussian 族（difficulty 版）上成立；论文须逐族声明（见 §2.2 修订）。
- §9 实验发现层第 1 条须按 §10.1 的双层次表述补充：叶对齐层面可辨识性强（总体差距 0.395），逐点层面近似等价存在。
- S2-B 的解析支柱（shared 可辨识条件 + symmetric 不可辨识）现已可由生成器与 §10.1–10.2 的总体计算支撑，缺的是该两族上的**程序化实验结果**（尤其 symmetric 族的结果仍未提供，Q7），以及 (b) 逐点层面的量化（计划 D3，须在 train 上做）。

---

## 11. 第三批材料补充审计（2026-12-24：direct-Q/hybrid 原始 JSON 与脚本）

新材料 sha256 前缀：`direct_q_diagnostic.json` `58077103e14bc890`、`direct_q_diagnostic.py` `da2244f4e8a09789`、`hybrid_root_model.json` `65605eb1a1daee9f`、`hybrid_root_model.py` `f4aa8800e69f84eb`（hybrid 脚本与 PDF 第 10–13 页逐字一致：`REG_COVAR=1e-4`、`OUTER=INNER=30`、测试后验分配等，§2–4 的代码审计结论不变）。

### 11.1 direct-Q JSON 复核：目标偏好已证实，几何形态未存储

- 与 PDF md 一致性：aggregate（maxΔR 均值 0.821、ARI>0.95 为 5/50、maxΔR>oracle 为 3/5、梯度误差 5.68e-11、oracle-init ARI 0.920±0.048）与逐种子值全部对得上。
- 新增可核查项（此前标"待原始 JSON"）：全部 50 个随机运行的 `frac_steps_nonincreasing=1.000`（无一例外），loss 均下降 0.37–0.86；oracle-init 运行 5/5 均下降 0.073–0.083，终点 ΔR 只比硬 oracle 高 0.0004–0.0048，ARI 降至 0.837–0.951，终点熵约 0.001（近硬分配）。即"从正确划分出发、沿目标下降离开正确划分"在数值上成立，不再依赖推测。
- 未存储项（维持 §7.1 修订）：脚本内 `optimize_q` 返回 q 与 final_logits，但主循环只落盘聚合诊断，**逐点分配、误分样本身份、错误在叶对（A1↔A2 等）间的分布均无记录**。"边界扰动"类几何解释在补逐点分析前只能标待验证；补法是另存逐点 pred 与真 fine 标签的混淆结构（属新增诊断，须在 train 上按计划 D3 做，不得再对已查看 test 批做几何归因后当确证）。
- 随机运行的平均 ARI 仅 0.522（逐种子均值 0.52±0.12），max ARI 均值 0.920——多数随机初始化落入 ΔR 较低的错误盆地，与 ρ≈0.90（ΔR–ARI，种子内）共同说明：目标在随机解之间有排序力、在最优点附近无语义分辨力。两个事实须并列陈述，不得只引其一。

### 11.2 hybrid JSON 复核：β 对 train 结构的影响同样为零（比此前结论更强）

- 逐种子逐运行的 train 指标（JSON 有存、md 未报）显示：同一数据集上 β∈{0,0.1,1.0} 的 `lfit` 逐位相同至 4 位小数，train ΔR 相同至 0.0001（β=1 时个别种子 +0.0001），train ARI 仅在入选初始化不同时有 ±0.006 级差异。seed=0 的 3 初始化×3 β 共 9 个运行 train 目标完全一致（1.4745）。训练熵随 β 略降（seed0：0.0192→0.0185），即 β 的可测效应只剩把 Q 略微变尖。
- 因此此前 §2.4 的限定可收紧：不只是"测试时后验抹平了 β"，而是**这套交替优化在 train 上也收敛到了与 β 无关的同一个（EM）不动点**。剩余未决的机制问题不变（ΔR 对 Q logits 在该不动点附近的梯度近零、还是内层 30 步 Adam 后被 M 步拉回），须 D2 分项梯度日志回答；但"β 在此实现中改变了学到的结构"已被 JSON 否定。
- 入选初始化逐种子×β 核对：β=0 与 β=1.0 的选择在 seed1/seed3 不同（gmm_init vs random0/random1），说明 val 选择在并列目标下近乎任意；这与 §3 的"对照不严格匹配"叠加后，任何跨 β 的细微差异都不可归因于 β 本身。
- 仍未补交：`root_soft_learning_20seeds.json`、`gate_diagnostics.json`（结论继续停留在 PDF md 层）；symmetric 族结果（Q7）、依赖锁定（Q4）、参数选择记录（Q5）、归纳/直推主设定选择（Q6）均无新信息。Q6 已有建议默认值（归纳为主、直推为诊断，见 `00_baseline_and_discipline.md` §7），待作者确认。

---

## 12. 第四批材料补充审计（2026-12-24：分支 zip 上传）

`paper2.zip`（提交 `c6a472b`）含 16 个 .py 文件；`hybrid_root_model.py`、`direct_q_diagnostic.py` 与先前附件逐字节一致。已解压落位 `zentropy_project/paper2/`（排除 pycache/macOS 残留）。包内无任何 results JSON，以下脚本均为"代码已审、数值未交"。此前"ε 从未变化"的表述须限定范围：**学习脚本（soft gate/hybrid/direct-Q）固定 ε=1，候选划分脚本则扫 ε∈{0.5,1,2}**。

新增已审脚本：

- **`multiseed_symmetric.py`（对称负对照的代码）**：20 种子 × 噪声 {0.1,0.3,0.5}，在整块生成数据上计算三种配对（correct/cross1/cross2）的 ΔR 并做配对差（correct−cross 用 z=1.96 区间，n=20 时 t₁₉ 更准，差异约 7%）。注意这仍是**候选评分**实验（用真 fine 造配对、只比 ΔR 值），不是学习实验；其结果 `multiseed_symmetric_subspace.json/md` 未交，故对称族维持"理论并列已证、实验数值未交"的状态不变。
- **`compare_identifiable.py`**：shared 族同口径，10 种子 × 噪声 × ε{0.5,1,2}；产出 `identifiable_subspace_partitions.json/md` 未交。它与 multiseed_symmetric 合起来是 S2-B 的候选层证据对（正/负对照的评分差），但注意二者用的 ε 网格与学习脚本的 ε=1 不完全重合，引用时须注明。
- **`compare_partitions.py`**：在已存 subspace npz（seed=100 单数据集）上比 correct/crossed/随机平衡划分，随机种子每 ε 重置为 0（跨 ε 配对比较同一组随机划分，设计良好）；md 注明未用 ΔR−H 停止规则，纪律合格。结果 `candidate_partitions.json/md` 未交。
- **`diagnostics.py`**：easy_v1 高斯层级（非零均值族）节点诊断 + 望远镜恒等式校验（Δ_tree 与 R_root−Σ_leaf pR 逐位相等，断言阈值 1e-10）。oracle 增益表按 ε∈{0.5,1,2} 列出 Δv、Hv 与 Δv−Hv——这是**以真标签计算的诊断表**，不是停止规则（脚本没有用它做接受决策），引用时须保持该区分；与均值非零族相关，§2.2 的未中心化限定在此适用。结果 `node_diagnostics.json/md`、`oracle_gain_table.json/md` 未交。
- **`recursive_tree_learning.py`（此前未见的完整树学习脚本）**：深度 2、方法 {recursive KMeans, recursive GMM, recursive soft gate}，在 identifiable（5 种子）/ difficulty easy·medium·hard（各 1 数据集 seed=100、单次划分 seed=0）/ symmetric（3 种子）三组数据上运行。接受规则为 val_select 置换分数 >0 且 mass_min ≥0.05（注意与根脚本的 P_MIN=0.1 不一致，脚本间阈值漂移须统一或逐脚本声明）；子节点在根 argmax 的 ≥30 样本子集上训练，预测用软乘积传播；软门控候选 5 初始化按 val_select 分数选。md 对 symmetric 组诚实注明"粗 ARI 对某一种约定配对不预期唯一可恢复"。结果 `recursive_tree_learning.json/md` 未交——这是论文二从"根节点实验"走向完整树主张所缺的关键数值。
- **`run_baselines.py`（paper2，与 paper1 同名不同脚本）**：easy_v1 已划分数据上的 flat KMeans(K=4)、RecursiveKMeans、Ward 聚类（train 拟合后以质心指派 val/test——Ward 本身无 inductive 规则，质心指派是该脚本的近似，行文须注明），标签映射只用 train。结果 `baseline_train_test.json/md` 未交。
- **`difficulty_baselines.py`**：RecursiveKMeans 在 easy/medium/hard 三个 seed=100 数据集上的单次评测（脚本内以随机种子 0 重新划分 60/20/20）。结果未交。
- **`make_hier_split.py` / `make_subspace_data.py`**：生成-/落盘已存 npz 数据的脚本（seed 0/100），无独立方法学问题；两个 npz 族ical 的生成路径在此闭合（在线生成 vs 落盘文件两条路径参数一致：shared 噪声 {0.1,0.3,0.5}、symmetric 噪声 {0.1,0.3,0.5}）。

**仍缺论文二结果文件清单**（代码已齐、数值未交）：`multiseed_symmetric_subspace`、`identifiable_subspace_partitions`、`candidate_partitions`、`node_diagnostics`、`oracle_gain_table`、`recursive_tree_learning`、`baseline_train_test`、`difficulty_baselines`，以及此前已列的 `root_soft_learning_20seeds`、`gate_diagnostics` 两份 JSON；另缺 `shared/coding_rate.py` 独立文件、依赖锁定（Q4）、参数选择记录（Q5）。冻结结论表（基线 §6）不变：对称族仍为理论负对照，补齐上述数值前不得升级表述。

---

## 13. 第五批材料审计：全部结果数值到齐（2026-12-24，`results.zip` + `shared.zip`）

本批补齐此前列出的全部缺失结果 JSON/MD，并闭合 `shared/coding_rate.py`（与 PDF 逐字文本一致；8 项 sanity check 全过，`coding_rate_checks.json`）。重复项（generate_data/metrics/manifest/三组已有结果/旧审计包/嵌套 bundle）逐字节一致。已落位 `zentropy_project/results/paper2/`。以下数值均已 JSON 复算；所有已看种子自此为探索性证据。仍缺依赖锁定（Q4）与参数选择记录（Q5）。

- **`multiseed_symmetric_subspace`（20 种子，候选层负对照）已验**：correct−cross1 配对差 @noise0.1 = +0.00031，t₁₉ CI [−0.00045, +0.00107]（胜 12/20）；@0.3 = +0.00148，CI [−0.00237, +0.00532]（11/20）；@0.5 = +0.00185，CI [−0.00321, +0.00691]（11/20）；correct−cross2 同样含 0。存储 CI 为 z 口径（比 t 窄约 5%），结论不变。ΔR 水平与总体解析值吻合（@0.1 均值 1.0919 vs 解析 1.0952）。**对称族的解析并列（总体严格相等，§11 已证）与 20 种子有限样本结果须分开陈述**：种子配对差与总体并列相容；CI 包含 0 本身不证明统计等价（未预设等价界值、未作等价检验）。仍非学习层证据，学习层见下条树实验。
- **`identifiable_subspace_partitions`（10 种子）已验**：correct−cross1 @noise0.1/ε=1 为 0.3913±0.0062（± 为 10 种子配对差的标准差；存储 z-CI [0.3875, 0.3952]，按 mean/std/n 复算 t₉ CI [0.3869, 0.3958]，远离 0），全部 noise×ε 组合正确配对均大幅领先，与总体差 0.3948 一致。候选层可识别性（正对照）数值闭合。
- **`candidate_partitions`（单数据集 seed100）**：crossed 略高于 correct（差 −0.003..−0.030，9 个组合全为负），是等值附近的有限样本噪声，与并列结论一致，单种子量级不得过度解读。
- **`node_diagnostics` / `oracle_gain_table`（easy_v1，均值几何族）已验**：望远镜恒等式差 4.44e-16。未中心化速率下子节点速率可高于父节点（A=4.8064 > root=4.7341），根 ΔR 仅 0.0216（ε=1）。**已测 oracle 节点与参数下全部 Δ−H < 0**（easy_v1，ε∈{0.5,1,2}：root −0.672，A −0.394，B −0.529 @ε=1）——足以否定在这些配置下把 ΔR−H>0 当停止规则，不作普遍定理。与 §基线纪律一致，今后不得再提。望远镜恒等式误差 4.4e-16 仅为实现自检通过，不验证树学习目标的有效性。加权限威增益 @ε=1：root 0.0216，A 0.1497，B 0.0818。
- **`recursive_tree_learning`（完整树，5/3 种子 + difficulty 各 1）已验，含 `root_info` 原文**：
  - Identifiable：recursive_gmm 粗 ARI 0.9584±0.0128、细 ARI 0.8430±0.0384（5/5 种子 4 叶）；soft gate 粗 0.9178 尚可但细仅 0.6138；recursive_kmeans 基本失败（4/5 种子根被拒或 ARI≈0）。与根实验一致：soft gate 的短板在子节点（其 oracle-parent 细 ARI 前置结果 0.6516 vs GMM 0.8611）。
  - **Difficulty（easy/medium/hard，均值几何族）：recursive_gmm 与 recursive_kmeans 的根划分被置换接受规则全部拒绝**（根 Δ≈0.021–0.030 < perm_q95≈0.033–0.038，score −0.004..−0.015，leaf_count=1，ARI=0），而同一 splitter 去掉接受规则后 RecursiveKMeans 粗 ARI 可达 1.000/0.970/0.893（`difficulty_baselines`，注意划分口径不同：60/20/20 seed0）。两个边界须拆开：被评分的候选是训练后 splitter 在 val_select 上的预测（GMM 后验/KMeans 硬分配），不是 oracle 真根。边界一（接受规则功效不足）：GMM/KMeans 候选根在 val_select 的 Δ（0.021–0.030）与 100 次置换的 q95（0.033–0.038）差距很小（score −0.004..−0.015；n_perm=100 时 q95 的 Monte Carlo 不确定性可观），在该设置下被拒绝；事后高 ARI 证据来自不同协议的无接受规则运行（`difficulty_baselines`，粗 ARI 1.000/0.970/0.893；划分口径也不同），提示该置换接受规则在此设置下出现漏接受/功效不足，不证明 ΔR 在所有场景失败。边界二（高分不保证语义）：soft gate 直接最大化 ΔR 使接受分数大幅为正（val Δ 0.17–0.32），但**粗 ARI≈0.000/−0.002/−0.003，细 ARI 仅 0.247/0.098/0.102**——在该族与当前优化设置下观察到高分（val ΔR）但与真值不一致的解；这只说明测试过的优化流程找到过此类解，未证明任何全局最优划分的性质，且应与 identifiable 族上 direct-Q 的根诊断分开报告。论文须把接受准则适用域写清楚，不得宣称通用停止/接受规则。
  - Symmetric：recursive_gmm 细 ARI 0.9603±0.0131 但粗 ARI vs 语义配对 −0.0025（ARI≈0 即与语义二分统计独立，实际选了另一合法配对），soft gate 同型（细 0.9338，粗 −0.0024）。**非可识别性在学习层得到行为确认**：细粒度可恢复、粗配对不可恢复。
- **`root_soft_learning_20seeds` 复算**：配对差存储值成立；t₁₉ CI [−0.0395, −0.0087]（存储 z CI [−0.0386, −0.0097]），soft_gate_selected 仍显著劣于 GMM-raw 0.024，胜 4/20。结论不变。
- **`gate_diagnostics`** 数值与此前 PDF 摘要一致（linear_raw 0.1082 → quadratic 0.8989 → mlp_product 0.9159 → gmm 0.9584；score–ARI 在各 gate 内 Spearman≈0，仅 pooled 为 0.705——池化相关主要由 gate 类型差异驱动，行文不得把 pooled 相关当作"分数可用于同族选 init"的证据）。
- **`baseline_train_test`（easy_v1 单划分 seed0）**：flat KMeans(K=4) 细 ARI 0.9409、RecursiveKMeans 粗 1.0000/细 0.9409、Ward（质心指派近似）0.9474。单划分探索性数值；与 difficulty 上的接受失败对照，说明该族上强基线本身无困难，困难专属于 ΔR 准则。

---

## 14. 措辞收紧与划分清单（2026-12-24，复核意见落实）

应外部复核意见修订 §13 表述，并补齐划分口径清单。撤回"只剩两项缺口"的说法（见基线 §10）。

**措辞收紧（§13 已同步修改）**：①对称族：总体解析并列与 20 种子有限样本结果分开陈述，CI 含 0 不作统计等价宣称（无预设等价界值）；`0.3913±0.0062` 的 ± 为配对差标准差，并给出 t₉ CI [0.3869, 0.3958]。②"ΔR 最优划分与真值无关"改为"在该族与当前优化设置下观察到高分（val ΔR）但与真值不一致的解"，不作全局最优性质宣称，并与 identifiable 族 direct-Q 根诊断分开报告。③difficulty 拆为两个边界：被评分候选是训练后 splitter 在 val_select 的预测（非 oracle 真根）；边界一为置换接受规则在该设置下的漏接受/功效不足（Δ 与 q95 差距小，n_perm=100 时 q95 估计粗；事后高 ARI 来自不同协议的无接受运行、划分口径亦不同），不证明 ΔR 在所有场景失败；边界二为高分不保证语义正确。④Δ−H<0 限定 easy_v1 已测 oracle 节点与 ε∈{0.5,1,2}；望远镜恒等式 4.44e-16 仅为实现自检。⑤区间：存储 CI 多为 1.96·SE 的 z 口径（脚本生成），可引用区间以逐种子复算的 t 区间为准（root_soft 20 种子：t₁₉ CI [−0.0395,−0.0087]，结论不变）。

**划分清单（paper2 侧；manifest 的"60/20/20"只描述存档 easy_v1 npz，不覆盖后期脚本）**：`baseline_train_test` 用存档划分 npz（`make_hier_split`，seed0，60/20/20，idx 排序）；`root_soft_learning`（5 种子）60/20/20（`root_soft_learning.py:166-167`，val 整体用于选择分数，无单独 val_evaluate）；`root_soft_learning_20seeds`、`hybrid_root_model`、`gate_diagnostics`、`recursive_tree_learning` 用四分 60/10/10/20（train/val_select/val_evaluate/test，各脚本 config 或 `split_four_way`）；`direct_q_diagnostic` 在 test 切分（400 点）上优化（transductive 诊断）；`difficulty_baselines` 重新以 seed0 做 60/20/20 分层划分（覆盖存档、不使用其原划分）；`recursive_tree_learning` 的 difficulty 组同样是四分（seed=0）。`candidate_partitions`、`node_diagnostics`/`oracle_gain_table`、`multiseed_symmetric_subspace`、`identifiable_subspace_partitions` 为整数据集诊断/候选评分（用真标签构造候选），无 train/test 划分，不得作泛化证据。各结果引用时以本清单为准。

---

## 15. 定稿补充：与复核结论的同步项（2026-12-24 第二轮复核落实）

本节把第二轮复核的限定表述同步到论文二侧记录，避免摘要与明细不一致：①对称族维持"总体解析并列 + 有限种子结果相容"，不作统计等价宣称；②difficulty 两边界（val_select 上训练后候选根的漏接受/功效不足；当前优化设置下高分低 ARI 解）按 §14 口径引用，不再合并为笼统的"ΔR 失败"；③ΔR−H 限定已测 oracle 节点/参数，望远镜恒等式仅为实现自检；④当前证据状态（与基线 §11、主张卡一致）：在指定共享子空间族上候选配对总体得分可区分、对称族总体并列，构成评分性质与边界证据；**尚未证明当前模型能可靠无监督学出层级，也未证明优于 GMM**。主推断设定决议见基线 §11（归纳式为主、transductive 仅诊断），主张卡 S2-A/S2-B 已同步更新。

---

## 16. D-P2 确认条件与 D1/D2 预运行协议落位（2026-12-24，未运行）

D-P2 已确认：归纳式为主推断。hybrid 叙事分两步写明——训练步（交替 m-step + Adam，目标含 −βΔR）决定参数，归纳步以训练后参数的后验 softmax 给新样本分配责任度，现行代码即如此（`hybrid_root_model.py` 的 `log_prob_with_params` 后验路径），β 不进入分配规则本身。进入下一轮准备但不启动完整 D1–D5：一页预运行协议见 `research/paper2_D1D2_prerun_protocol.md`（待作者锁定）。协议冻结的关键修正（针对现行代码已核实的不对齐）：β=0 与 β>0 同路径同预算（现行 β=0 走单独 `fit_em`）、协方差正则统一（现行 hybrid 1e-4 vs sklearn 1e-6，主档统一 1e-6、1e-4 为预登记敏感性档）、跨 β 选择改用单一 β 无关判据（val_select 对数似然，现行各 β 复合目标不可横比）、逐项梯度/质量/条件数日志、仅基于 val 的停止条件（编码率项未稳定改变归纳预测即停该路线）。本轮仅设计，未运行任何诊断。

---

## 17. D1/D2 协议 v2（七项复核落实，待签核、未运行）

针对复核七项修订 `research/paper2_D1D2_prerun_protocol.md` 为 v2：①验证选择（分支内按 val_select 边际对数似然选 init，仅作报告代表）与 β 配对效果比较（同种子/同 init/同预算全配对）严格分开，β 不由验证集选；②ℓ_val 写成精确边际公式（τ=1 精确后验时熵形式等价，但协议直接用边际式、复合目标不跨 β 横比）；③分配差异先以训练参数均值 Hungarian 对齐，硬差异取对齐后值并报告两置换较小者，软差异报对齐后平均 L1；④1%/4-of-5 定位为停止启发式（聚合层级：种子内 3 init 的 d_hard 中位数），非等价结论，val_evaluate 因用于停止成为开发决策集；⑤β=0 臂更名"匹配的 β=0 交替优化对照"，sklearn GMM 为单独外部基线并显式参数+版本落盘；⑥固定步数只控预算、无收敛证据时只能写"当前优化预算下未观察到稳定变化"，交替更新不称 EM（正则 M 步非精确 M 步、单调性未验）；⑦适用域限定 identifiable 叶均值零族（M=Σ），不推广。协议正文已贴交复核逐项签核；签核前不运行。
