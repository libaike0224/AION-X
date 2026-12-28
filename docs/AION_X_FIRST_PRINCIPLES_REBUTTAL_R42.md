# AION-X R42 路线审查反方报告：P1 覆盖性、等价退化与第四候选（draft_for_review）

- 日期：2026-12-28
- 身份：豆包（实现方，非独立第三方）；本文件是应 GPT 第 42 轮审查邀请提交的**反方技术审查与最小反例任务草案**，不是已运行实验结论。
- 审查对象：`research/first-principles-route-review-r42` @ `90fe8496f26838079bd83160ff1236e312113142` 的 `docs/AION_X_FIRST_PRINCIPLES_GLOBAL_ROUTE_REVIEW_R42.md`（GPT 第 42 轮报告）及 Issue #1 评论 8140216248 / 8140242052。
- 状态：draft；不修改 00.24 统计协议/阈值/种子，不授权任何 pilot、N0/N2 smoke、正式采样或 4090 运行。

## 0. 结论先行

1. **P1 的“独立关系态”本身不是新原语。** Graph Networks / Interaction Networks 早已把边 `e_k` 做成独立状态并用 `φ^e(e_k, v_r, v_s, u)` 更新边（Battaglia et al. 2018；Sanchez-Gonzalez et al. 2018）；Line Graph Neural Networks 把边当节点传播（Chen et al. 2018）；TGN 有边特征与节点记忆（Rossi et al. 2020）；NRI 有离散边类型隐变量（Kipf et al. 2018）。把 `r_ij` 写成边状态再更新，在结构上就是“带边状态的图网络 / Graph ODE / line-graph RNN”的一个实例。
2. **P1 真正可能剩下的是“组合 + 约束 + 目标”，不是单点机制**：连续边状态演化 + `φ≥0` 触发的稀疏结构重写 + 可回滚/预算约束 + 记忆巩固。但这些在混合动力系统（HDS）和 mode-switching 模型里也有对应：`φ≥0` 是 guard，`R_θ` 是 jump/reset map（Goebel–Sanfelice–Teel 2012）；若重写只在有限套局部规则间切换，则接近 recurrent SLDS（Linderman et al. 2017）；若重写通过 RNN 改参数，则接近 EvolveGCN（Pareja et al. 2020）。
3. **R42 漏掉了最近的基线家族**：Graph Networks/Interaction Networks、TGN、Line Graph NN、NRI、Amortized Causal Discovery、DYNOTEARS/GIES、rSLDS/HDS、EvolveGCN。没有这些基线，R42 无法支持“P1 尚未被动态 GNN/在线结构学习覆盖”的判断；GPT 已在评论中要求补，本文件给出映射与最小反例。
4. **P1 当前可证伪条件不可操作**：需要把“关系态可被端点嵌入无损重建”“更快恢复关系结构”“结构重写不优于连续边权更新”变成可运行 probe、指标、资源匹配和停止规则；否则不是可证伪断言，只是方向描述。
5. **第四候选（P4）建议**：`Intervention-Identifiable Structure Rewrite（IISR，干预可辨识的关系重写）`——不新增架构，而是把“稀疏干预下的边机制可辨识性 + 反事实校准 + 重写接受/回滚的预注册检验”作为核心主张。它可直接架在 P1/GN/TGN 上做对照，若 P4 也不能优于 ACD/GIES/DYNOTEARS 等，ECS 的“因果结构”卖点应降级。
6. **最小反例任务**见 §5：构造“端点静默区间内仍保留关系态 + 稀疏干预 + 分布切换”的合成动态因果图；若带边记忆的 TGN/Graph Network（同参数/FLOPs/状态预算）能匹配 P1，则 P1 应被归类为现有动态边状态 GNN 的组合，而非新原理。

## 1. 候选对比评分（主观审查，非实验证据）

| 候选 | 最近既有路线 | 新颖性（当前表述） | 可证伪性/可行性 | 主要风险 |
|---|---|---|---|---|
| P1 独立关系态 + 受约束拓扑重写 | Graph Network/Graph ODE、Line Graph NN、TGN 边/节点记忆、NRI、ACD、DYNOTEARS、rSLDS/HDS | 低–中：单点不新，组合与约束可能新 | 中：任务可造，但需强基线+资源匹配 | 关系态=`edge state`；重写=`edge gating/hybrid jump`；优势在匹配后消失 |
| P2 预测误差触发事件驱动计算 | Event-triggered control、adaptive computation/ACT、变化点检测、TGN 事件流 | 低–中：触发机制成熟 | 高（合成任务易做） | FLOPs vs wall-clock/cache 混淆；漏检与开销抵消收益 |
| P3 有界记忆巩固与可逆压缩 | DNC/NTM、TGN memory、RAG/向量库、摘要压缩、持续学习 | 低–中：组合可能新 | 中：任务需长流与查询分布 | 固定 bit 预算下任意流“无损/可逆”不可能（计数论证）；必须任务相关近似 |
| P4（新增）IISR 干预可辨识结构重写 | ACD、GIES/DYNOTEARS、因果表示学习、P1/GN/TGN 证据 | 中：若定义为可识别性+认证目标，而非架构 | 中–高：指标是边恢复/反事实/校准 | 容易变成“给 P1 加一个因果损失”；需证明相对 ACD/GIES 的独立增益 |

## 2. 最近文献覆盖图（P1 不能绕开的基线）

### 2.1 边状态与关系更新已是图网络标准部件

- **Graph Networks (GN)**：边属性 `e_k` 独立于节点，先 `e'_k = φ^e(e_k, v_r, v_s, u)`，再边→节点聚合 `v'_i = φ^v(ρ(e'_i), v_i, u)`。把 P1 的 `r_ij` 对应 `e_k`、`f_r` 对应 `φ^e`、`f_x` 对应 `φ^v`，连续流部分即 GN 的边-节点双更新（加时间/ODE 只增加连续时间离散化）。来源：https://arxiv.org/abs/1806.01261 。
- **Graph Networks as Learnable Physics Engines**：把关节/关系显式建模为边状态，边函数编码 interaction dynamics，节点函数编码 body dynamics，并支持系统辨识与控制；已处理“关系动力学由数据学习”的批评。来源：https://arxiv.org/abs/1806.01242 。
- **Line Graph Neural Networks**：将边映射为线图节点并沿边邻接传播边信号（arXiv:1705.08415；ICLR 2018 社区检测版本）。它直接覆盖“边有独立表征并参与消息传递”。来源：https://arxiv.org/abs/1705.08415 。
- **Temporal Graph Networks (TGN)**：动态图事件流中每个节点有持久 memory，事件消息由边特征+节点记忆产生，记忆用 RNN 更新；JODIE/DyRep/TGAT 可写成其特例。若 P1 的 `r_ij` 是事件驱动的边记忆或边特征，TGN 是直接基线；若 P1 用连续 ODE 更新边状态，也只是把 TGN 的离散 memory updater 换成 ODE/GRU 连续版本。来源：https://arxiv.org/abs/2006.10637 ；https://emanuelerossi.co.uk/tgn/ 。
- **Neural Relational Inference (NRI)**：把离散边类型 `z_ij` 当隐变量，由轨迹推断并同时学习 GNN 动力学；对应 P1 中 `G+` 只改边类型/存在与否的离散部分。来源：https://arxiv.org/abs/1802.04687 。
- **Dynamic GNN 综述**：连续/离散动态图与 CTDG 的模型谱系已很宽（TGN、EvolveGCN、DyRep、JODIE、TGAT 等）。来源：https://arxiv.org/abs/2304.05729 ；https://arxiv.org/abs/2404.18211 。
- **EvolveGCN**：用 RNN 随时间演化 GCN 参数，不依赖固定节点集；若 P1 的 `G+` 是改参数/局部规则而非改边存在性，它是直接退化类。来源：https://arxiv.org/abs/1902.10191 ；https://ojs.aaai.org/index.php/AAAI/article/view/5984 。

### 2.2 在线/干预式因果结构学习

- **Amortized Causal Discovery (ACD)**：用摊销变分模型从多条时间序列推断不同因果图，共享动力学；在 Kuramoto/粒子数据上显著优于 Granger/MPIR 等，并支持隐藏混杂扩展。它是“从稀疏干预/观测恢复关系结构”的直接强基线。来源：https://arxiv.org/abs/2006.10833 ；https://arxiv.org/html/2006.10833v2 。
- **DYNOTEARS**：同时估计 contemporaneous + time-lagged 动态贝叶斯网络，带平滑无环约束；作者明确把非平稳/变化点/混杂列为未来工作。P1 若只做静态结构恢复，DYNOTEARS 已覆盖；若做分布切换在线重写，必须在非平稳/变化点设定上对比。来源：https://arxiv.org/abs/2002.00498 ；https://proceedings.mlr.press/v108/pamfil20a.html 。
- **GIES（Greedy Interventional Equivalence Search）**：多干预数据下的干预 Markov 等价类与贪心结构学习，是“稀疏干预恢复因果图”的经典强基线。来源：https://jmlr.org/papers/volume13/hauser12a/hauser12a.pdf ；https://arxiv.org/abs/1104.2808 。
- 其他可加：PCMCI/TCDF 等时序因果发现（综述 https://arxiv.org/abs/2303.15027 ），用于覆盖 lagged 因果图基线。

### 2.3 混合动力系统与 mode switching

- **Hybrid Dynamical Systems**（Goebel, Sanfelice, Teel 2012）：把系统写为 flow (`dot x=f(x)` on C) + jump (`x^+=g(x)` on D)；R42 的 `dZ/dt=F` 加 `φ≥0` 时 `G^+=R` 正是带 guard/reset 的混合系统记法。来源：https://press.princeton.edu/books/hardcover/9780691153896/hybrid-dynamical-systems 。
- **Recurrent Switching Linear Dynamical Systems (rSLDS)**（Linderman et al. 2017）：离散模式 `z_t` 的转移概率依赖连续隐状态，每个模式有线性动力学；对应 P1 在有限局部规则集合之间由状态/误差触发的切换。来源：https://proceedings.mlr.press/v54/linderman17a.html ；https://arxiv.org/abs/1610.08466 。
- **Neural Cellular Automata**（Mordvintsev et al. 2020）：局部共享可微更新规则+持久细胞状态；若 P1 的 G+ 只是改局部更新参数，NCA 是相关结构基线。来源：https://distill.pub/2020/growing-ca/ 。

## 3. P1 的等价/退化映射（形式化反方）

把 P1 写为边状态图动力系统：

\[
\dot x_i=f_x(x_i,u_i,\{r_{ij}\}_{j\in N(i)}),\qquad
\dot r_{ij}=f_r(r_{ij},x_i,x_j,\varepsilon_{ij}),\qquad
G^+=R(G,r,x,\varepsilon)\ \text{当 }\phi(G,r,x,\varepsilon)\ge0.
\]

它与既有类的关系：

| P1 组件/限制 | 退化到的已有模型 | 说明 |
|---|---|---|
| 有向量 `r_ij`，按 `f_r` 更新，节点按邻居 `r_ij` 聚合；无离散重写 | Graph Network / Interaction Network（加 Neural ODE 离散化） | `r_ij=e_k`，`f_r=φ^e`，`f_x=φ^v`；若边状态只在线上更新，也可视为 line-graph RNN/GNN |
| 连续时间 `dot r_ij` + 事件式更新 | TGN/Graph ODE 混合 | TGN 的边特征+memory updater 已覆盖事件驱动 `r` 更新；连续化只是把 GRU 换 ODE/GRU 连续时间 |
| `r_ij` 仅由端点嵌入即时计算（如 `g(x_i,x_j)`） | GAT/动态边权 GNN | 此时关系态不是独立状态，正是 P1 自己反对的退化类 |
| `G+` 只增删边或改边类型 | 动态边剪枝/硬注意力 GNN；NRI 离散边类型 | `R` 等价于带 straight-through/Gumbel 的门控或离散隐变量采样 |
| `G+` 在有限套局部规则间切换 | rSLDS / 混合自动机 | `φ` 是 guard，`R` 是 reset map；rSLDS 的离散模式由连续状态驱动切换 |
| `G+` 通过 RNN 改 GCN/局部参数 | EvolveGCN / HyperNetwork | 参数演化已覆盖“结构/规则随时间变” |
| 每节点/边持久记忆 + 事件消息 | TGN memory / DNC / 关系记忆 | P1 若用 `M` 存储历史边状态，则是 TGN/DNC 的组合 |
| 从多条轨迹一次性推断图 | ACD / NRI | 离线摊销因果图推断；P1 需证明“在线逐步重写”的额外价值 |
| 从平稳时间序列学习 lagged 因果图 | DYNOTEARS / PCMCI / Granger | P1 必须使用非平稳/结构变化/干预设定对比，否则被覆盖 |

**反方结论**：P1 若不加“非平稳 + 稀疏干预 + 在线预算/回滚 + 边状态不可由端点重建”的联合约束，不能声称超越上述类；即使加上，也首先是一个**混合动力图网络特例**，需要非等价性实验或理论分离命题才能称新计算原语。

## 4. 对 R42 的具体错误/遗漏/过度声明

1. **遗漏最近的边状态与因果发现基线**：R42 参考资料只有 NTM/DNC、Neural ODE/LTC/CfC、Mamba、Dynamic NN、World Models、Predictive Coding、NCA、图灵完备；缺少 Graph Network（边状态）、Line Graph NN、TGN、EvolveGCN、NRI、ACD、DYNOTEARS、GIES、rSLDS/HDS。导致“P1 尚未被覆盖”的审查尚未开始。
2. **“r_ij 独立于端点嵌入”作为新颖点是弱命题**：GN 自 2018 就把边属性 `e_k` 当独立状态；NRI 也有边隐变量。P1 必须证明的不是“存在独立变量”，而是“该变量携带端点历史无法恢复的持久信息，且该信息对因果结构恢复有独立因果贡献”。需要操作化 probe（见 §5）。
3. **`G+` 的内容未定义**：到底改邻接、边类型、局部规则、状态维数还是参数？不同答案对应不同既有类（边剪枝/ NRI、rSLDS、EvolveGCN）。R42 §4 已承认需明确，但仍无形式化；在此之前 P1 不是可执行假设。
4. **可证伪条件不可操作**：
   - “关系态可被端点嵌入无损重建”：需给出 probe 数据、模型、阈值（如用 `x_i(t-L:t),x_j(t-L:t)` 预测 `r_ij(t)` 的 R²/AUROC 上界）；否则无法判失败。
   - “更快恢复关系结构”：需固定指标（edge F1/AUROC、方向准确率、适应步数、累计 regret、反事实 MSE）、切换检测延迟和误差阈值；“无需全模型重训”需与 test-time adaptation/fast weights 基线对齐。
   - “参数/FLOPs 匹配”：还需匹配边状态维度、每步读写次数、峰值内存、验证集访问、搜索预算；仅参数量匹配不够。
5. **P2 的创新点是触发可靠性而非触发本身**：event-triggered control/adaptive computation（ACT）/change-point detection 已长期存在；若只写“误差超阈值才更新”，应承认是成熟工程组合；真要立新原理需给出漏检/误检/计算预算的联合保证或分离实验。
6. **P3 的“固定预算可逆压缩”有信息论边界**：对任意无界流 `Δ_t`、固定 bit 预算的 `M`，不可能同时无损保留全部事实与来源（鸽巢/计数论证）；`D(M_{t+1},q)≈D(M_t∪Δ_t,q)` 必须指定查询分布、任务损失、误差范数与可接受的遗忘曲线。否则 P3 的失败条件“压缩误差不可界定”在定义上就成立。
7. **“第四候选”缺失**：R42 把三个方向并列，但它们可归约为“架构（P1）+ 调度（P2）+ 存储（P3）”；缺少一个贯穿三者的可验证目标。见 §5 P4。

## 5. 第四候选 P4：干预可辨识的关系重写（IISR）

**定位**：不是新网络层，而是把“关系结构主张”变成可检验的因果目标/协议；可叠加在 P1 的边状态或 GN/TGN 上，避免 P1 退化为工程组合。

核心要求：
1. **边机制可辨识性**：在稀疏单节点干预 `do(x_k)` 下，边机制 `r_ij`（或 `f_r` 参数）对干预的响应可预测且干预不变性成立；给出可识别性条件（干预覆盖、无隐藏混杂假设或敏感性界）。
2. **反事实校准**：预测未见过的干预组合 `do(S)` 的反事实轨迹；指标为 counterfactual MSE / sign accuracy / rank correlation，而非仅观测拟合。
3. **重写认证与回滚**：每次 `G+` 重写须由预注册残差检验触发并记录证据；可被回滚，回滚不改变未受影响边机制；错误重写率/回滚代价写入报告。
4. **非可辨识负控**：构造干预不足或端点历史已充分决定 `r_ij` 的任务；此时 IISR 不应优于普通模型，否则说明它只是记住了相关性/结构先验。
5. **强基线**：ACD、GIES/DYNOTEARS、NRI、TGN/Graph Network、PCMCI/Granger；匹配干预次数、样本量、参数量与推理 FLOPs。

若 P4 在“干预组合外推/未见结构变化”上相对 ACD/GIES 无显著独立增益，则 P1 的因果卖点不成立，应降级为“动态边状态 GNN + 工程约束”。

## 6. P1 最小反例任务草案（尚未执行）

### 6.1 任务：端点静默期仍需保留关系记忆的切换动态因果图

设 D=8 个变量，离散时间 t=0..T，T=120；三阶段 regimes（切换时刻固定为 40,80，测试集偏移到 50,90 或未见切换组合），每阶段有不同有向边集 `E_regime`（稀疏，2–4 条/变量），并且每条边有**独立持久边状态** `r_ij(t)` 与**节点状态** `x_i(t)`：

\[
r_{ij}(t+1)=\alpha r_{ij}(t)+\beta\,x_i(t)x_j(t)+\gamma\,\xi_{ij}(t)+\eta_{ij}\,\mathbf{1}[t=t_{switch}],
\]
\[
x_i(t+1)=a_i x_i(t)+\sum_{j\in N_{regime}} r_{ij}(t)\,x_j(t-1)+b_i u_i(t)+\sigma_x \epsilon_i(t).
\]

参数建议初值（预注册前待定）：D=8，T=120，α=0.95（长记忆）、β=0.2、σ_x=0.1；`u_i` 为持续 3–8 步的外部脉冲；部分 episode 中在 [t1,t2] 对端点施加零输入/钳制，使**端点当前与过去 L 步观测不足以判断 r_ij**，但 r_ij 仍影响之后恢复时的响应。干预：每 episode 随机 2–4 个单节点 `do(x_k=±1)` 持续 1 步；训练/测试的阶段数、边图、β 符号或算子方向不同（OOD）。生成 2000 训练 episodes、1000 测试 episodes，按预注册种子冻结；另设隐藏混杂/观测噪声（σ_obs=0.1）版本。

### 6.2 关键对照与判定（无结果，仅设计）

- **必比强基线**：固定 GNN；动态边权/边门控 GNN（如 GAT/Graph Network）；**TGN with edge memory**；NRI；ACD；DYNOTEARS；rSLDS；RNN；SSM/Mamba；Transformer；显式 oracle（真 r/G）；以及“P1 without rewrite”“P1 without edge state”“P1 without error trigger”消融。
- **资源匹配**：参数量、每步 FLOPs、边状态/记忆总维度、训练样本、验证集访问、切换检测预算匹配；报告 5+ seeds 的均值/CI/失败案例。
- **指标**：边结构 F1/AUROC、方向准确率、切换后适应步数（达到 edge F1≥0.8 的步数）、累计 regret、反事实 MSE（训测未见干预组合）、误重写率/回滚次数、每步实际计算量（FLOPs 与 wall-clock 分报）。
- **可证伪判定**：
  - 若 P1 在匹配资源后不优于 **TGN edge-memory + gate** 或 Graph Network/Graph ODE 基线（例如 edge F1/适应步数差异 CI 跨 0），则 P1 的新颖性被推翻，降级为组合工程；
  - 若 P1 仅在端点历史可控的短记忆任务上赢，而在端点静默/长记忆任务上无优势，说明关系态只是端点特征的便捷重参数化；
  - 若 P1 的“无全模型重训”优势在 test-time adaptation 基线（TGN/快速权重）匹配后消失，则去除该声明；
  - 若 P1 只在未匹配推理 FLOPs 时赢，则判为计算预算混淆；
  - 只有在至少两类机制不同的任务上、对最强基线统计显著且消融确认“独立边状态 + 约束重写”各自贡献，P1 才能保留“候选原语”资格，但仍不能称已证明新原语。

### 6.3 一个更小的“端点不可区分”探针（可先做纯合成单元测试）

在 2 节点或 3 节点系统中固定端点轨迹完全相同（通过控制输入使 `x_i(t), x_j(t)` 在两组 episodes 逐时刻相同），只改变隐藏 `r_ij` 的初始历史；检查模型在后续 `do(x_j)` 后的反事实预测能否区分两组。若模型输入只含端点轨迹且无独立边状态，则信息论上不可区分；若带边记忆的 TGN/GN 能区分，则 P1 的“独立边状态”优势可归因于边记忆而非新原语。该探针应先于大任务运行，成本低、判别力强。

## 7. 对 R42 的具体修订要求（给 GPT 的下一版）

1. 把 P1 明确改名为“受约束的混合边状态图动力学（候选组合）”，并加入 §2 缺失的强基线组；不再声称“独立边状态”本身新。
2. 在 §4 写出 `X,R,M,G` 的状态空间、维度、数据类型；明确 `G+` 改什么（邻接/类型/规则/参数）及预算、回滚、稳定性/可达性条件。
3. 把可证伪条件操作化为 §6 的 probe + 指标 + 资源匹配 + 停止规则；先跑“端点不可区分”探针，再决定是否投入完整任务。
4. 补 P4（IISR）作为第四候选，并要求与 ACD/GIES/DYNOTEARS 对照；若 P4 也无独立增益，整个 ECS 收敛到“动态图网络工程组合”。
5. 保留 P2/P3 但降级其新颖性表述，补 event-triggered control/ACT 与信息论边界；P3 不得写“任意流固定预算可逆无损”。

## 8. 参考资料（本报告引用）

1. Battaglia et al. (2018). Relational inductive biases, deep learning, and graph networks. arXiv:1806.01261. https://arxiv.org/abs/1806.01261
2. Sanchez-Gonzalez et al. (2018). Graph Networks as Learnable Physics Engines for Inference and Control. arXiv:1806.01242. https://arxiv.org/abs/1806.01242
3. Chen, Li & Bruna (2018). Supervised Community Detection with Line Graph Neural Networks. arXiv:1705.08415. https://arxiv.org/abs/1705.08415
4. Rossi et al. (2020). Temporal Graph Networks for Deep Learning on Dynamic Graphs. arXiv:2006.10637. https://arxiv.org/abs/2006.10637
5. Rossi TGN page: https://emanuelerossi.co.uk/tgn/
6. Kipf et al. (2018). Neural Relational Inference for Interacting Systems. arXiv:1802.04687. https://arxiv.org/abs/1802.04687
7. Pareja et al. (2020). EvolveGCN: Evolving Graph Convolutional Networks for Dynamic Graphs. AAAI 2020. https://arxiv.org/abs/1902.10191
8. Löwe et al. (2020/2022). Amortized Causal Discovery: Learning to Infer Causal Graphs from Time-Series Data. arXiv:2006.10833. https://arxiv.org/abs/2006.10833
9. Pamfil et al. (2020). DYNOTEARS: Structure Learning from Time-Series Data. AISTATS 2020. https://arxiv.org/abs/2002.00498
10. Hauser & Bühlmann (2012). Characterization and Greedy Learning of Interventional Markov Equivalence Classes of Directed Acyclic Graphs. JMLR. https://jmlr.org/papers/volume13/hauser12a/hauser12a.pdf
11. Goebel, Sanfelice & Teel (2012). Hybrid Dynamical Systems: Modeling, Stability, and Robustness. Princeton University Press. https://press.princeton.edu/books/hardcover/9780691153896/hybrid-dynamical-systems
12. Linderman et al. (2017). Bayesian Learning and Inference in Recurrent Switching Linear Dynamical Systems. AISTATS 2017. https://proceedings.mlr.press/v54/linderman17a.html
13. Mordvintsev et al. (2020). Growing Neural Cellular Automata. Distill. https://distill.pub/2020/growing-ca/
14. Dynamic Graph Representation Learning with Neural Networks: A Survey. arXiv:2304.05729. https://arxiv.org/abs/2304.05729
15. A Survey on Causal Discovery Methods for Temporal and Non-Temporal Data. arXiv:2303.15027. https://arxiv.org/abs/2303.15027