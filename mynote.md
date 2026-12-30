# `rule_lattice`、`neural_v1`、`neural_v2` 设计与代码精读笔记

这份笔记面向初学者，用**中文讲解 + 英文代码关键词**拆解本项目的核心规划器：它们为什么这样设计、代码怎么跑起来的、三者到底差在哪里。

---

## 1. 一句话总览（Big Picture）

本项目没有让神经网络直接预测方向盘转角和油门（End-to-End Control Regression），而是采用工业界常用的**分层混合架构（Hybrid Hierarchical Architecture）**：

> **先用物理采样出几十条候选轨迹 → 再用硬规则把危险轨迹全踢掉 → 最后只让规则或神经网络在“安全轨迹”里挑最好的一条。**

最核心的工程事实是：**`rule_lattice`、`neural_v1`、`neural_v2` 共用了 95% 的代码**。
- [NeuralLatticePlanner](src/planners/neural_lattice.py#L24) 直接继承自 [RuleLatticePlanner](src/planners/lattice_rule.py#L82)；
- 三者共享完全一样的参考线、采样器、安全盾、特征提取器和闭环执行逻辑；
- **唯一区别只有 `score_candidates()` 这个打分函数**，由此构成严格的 **1-to-1 消融对比（Ablation Study）**。

```text
当前自车状态 x_0
  ├─► SmoothFrenet + MapContext（平滑参考线、曲率限速 v_curv、合法同向车道走廊）
  ▼
FrenetLatticeGenerator.generate()（五次横向 × 四次纵向多项式，生成 K <= 60 条未来 2.0s 轨迹）
  ▼
SafetyShield.check_candidates()（硬过滤：OBB 碰撞 / 越界 / 逆行 / 加速度超限）
  │
  ├─► [有安全轨迹] extract_features() 提取 (K, 24) 相对特征矩阵
  │      ├─ rule_lattice -> _compute_rule_scores()          手工经验公式打分
  │      ├─ neural_v1    -> MLPTrajectoryScorer             MLP + 均值对比池化 [h, h - ctx]
  │      └─ neural_v2    -> AttentionTrajectoryScorer       Set-Transformer 自注意力打分
  │            └─► argmax(score) 选出最优安全轨迹
  │
  └─► [全部被过滤] 两级兜底（Fallback）
         1. generate_emergency_stop() 沿当前车道平稳刹停（若安全）
         2. select_least_unsafe_candidate() 选最晚碰撞、不出界、末速最低的轨迹
```

---

## 2. 闭环主循环：代码是怎么一步步动起来的？

在评测入口 [run_single_episode()](src/eval/benchmark.py#L63-L110) 中，仿真以固定步长 `dt = 0.1s` 推进，采用 **滚动时域控制（Receding Horizon Control, RHC）**：

1. **初始化 `reset()`**：建立平滑参考线 `SmoothFrenet`、地图上下文 `MapContext`、采样器 `FrenetLatticeGenerator` 和安全盾 `SafetyShield`，从 `planning_problem` 推断目标巡航速度 `desired_v`。
2. **每步推进 `step(time_step)`**（[lattice_rule.py](src/planners/lattice_rule.py#L329-L350)）：
   - 每隔 `replanning_frequency = 3` 步（即 `0.3s`）调用一次 `_plan_from_state(curr_state)` 重新规划未来 `horizon_steps = 20` 步（`2.0s`）的轨迹；
   - 中间未重规划的步数直接顺着上次选中的 `_active_traj` 往下取下一帧状态。
3. **两种他车预测模式 `prediction_mode`**（[lattice_rule.py](src/planners/lattice_rule.py#L230-L236)）：
   - `"oracle"`：直接读取 XML 里预录的他车未来 `t0..t0+20` 步真值位置；
   - `"cv"`（Constant Velocity）：只读取 `t0` 时刻快照，用 `extrapolate_boxes_cv()` 做恒速直线外推（更贴近真实感知条件）。

---

## 3. 共享物理底座（三者完全相同的部分）

### 3.1 参考线平滑与合法走廊：`SmoothFrenet` & `MapContext`
- **[SmoothFrenet](src/common/frenet.py#L14)**：CommonRoad 原始车道中心线是分段折线，接头处直接求导会产生曲率毛刺。`SmoothFrenet` 先按 `1.5m` 等弧长重采样，再用三次样条（`CubicSpline`）+ `savgol_filter` 平滑出连续的参考航向 `yaw(s)` 和曲率 `kappa(s)`，进而算出**舒适曲率限速（Curvature Speed Limit）**：
  $$v_{\text{curv}}(s) = \min\left(\sqrt{\frac{a_{\text{lat,max}}}{|\kappa(s)|}},\; v_{\max}\right)$$
- **[MapContext](src/common/map_utils.py#L11)**：沿 `s` 网格追踪 `adj_left_same_direction` / `adj_right_same_direction` 同向相邻车道链，预算出每个纵向位置的合法可行驶横向走廊 `[d_right_bound, d_left_bound]`（避免拐入对向车道或路肩），并提供当前位置合法车道中心 `legal_lane_targets()` 与断头道剩余距离 `lane_end_distance()`。

### 3.2 候选轨迹采样：`FrenetLatticeGenerator`
在 Frenet 坐标系中（`s` 为沿路弧长，`d` 为偏离参考线横向距离），[FrenetLatticeGenerator.generate()](src/common/lattice.py#L221-L303) 把二维轨迹规划拆解为两个一维解析多项式：
- **横向（Lateral）`d(t)`**：用**五次多项式（Quintic Polynomial）** `_quintic_lateral()`，从当前 $(d_0, \dot{d}_0, \ddot{d}_0)$ 平滑过渡到目标横向位置 $(d_{\text{target}}, 0, 0)$。目标 `d_targets` 包含：参考线 `0.0`、左右合法相邻车道中心、以及随当前车道宽缩放的车道内微调偏移 `±nudge`（`clip(0.24 * lane_width, 0.35, 0.9)`）。
- **纵向（Longitudinal）`s(t)`**：用**四次多项式（Quartic Velocity-Keeping Polynomial）** `_quartic_longitudinal()`，从 $(s_0, \dot{s}_0, \ddot{s}_0)$ 过渡到目标末速度 $(v_{\text{target}}, 0)$。目标 `v_targets` 涵盖：`0.0` 刹停、强/弱减速、保持当前车速、轻/快加速，以及受前方曲率限速约束的 `v_cap`。
- **笛卡尔积展开**：`len(d_targets) × len(v_targets)` 组合出最多 `max_candidates = 60` 条轨迹，通过 `frenet_to_cartesian()` 变回世界坐标 `(x, y, yaw, v, a_lon, a_lat, jerk)`。

### 3.3 硬安全过滤与两级兜底：`SafetyShield`
在任何打分器看到特征之前，[SafetyShield.check_candidates()](src/common/safety_shield.py#L209-L279) 会先对所有候选逐一执行 4 项硬否决（返回布尔掩码 `feasible_mask`）：
1. **`collision`**：用二维分离轴定理 `_obb_overlap_batch()`（Oriented Bounding Box SAT，含纵横向余量 `0.25m / 0.15m`）检查未来 20 步是否与动/静态障碍物重叠；
2. **`offroad`**：是否越过 `MapContext` 给出的同向走廊 `[d_right, d_left]`；
3. **`wrong_way`**：航向角与参考线切向夹角是否超过 `85°`；
4. **`dyn_fail`**：是否超出物理极限（`|a_lat| > 8.0 m/s²` 或 `|a_lon| > 9.0 m/s²`）。

**如果 60 条候选全部被过滤怎么办？**（[lattice_rule.py](src/planners/lattice_rule.py#L266-L303)）
- **一级兜底**：调用 `generate_emergency_stop()` 生成沿当前 `d0` 以 `-6.0 m/s²` 减速的刹停轨迹，检验它无碰撞且不出界则执行；
- **二级兜底**：若刹停也会撞或出界，调用 `select_least_unsafe_candidate()` 在已有候选中挑“不逆行、不出界优先，首次碰撞时刻最晚（Time-to-Collision 最大）、末速度最低”的轨迹。

### 3.4 24 维相对特征：`extract_features()`
[extract_features()](src/common/lattice.py#L305-L485) 为每条候选提取 **24 维纯 Ego/Frenet 相对特征**（形状 `(K, 24)`，**完全不含全局 `(x, y)`**，所以换国家/城市地图也能直接用）：

| 分组（索引） | 包含特征（`FEATURE_NAMES`） | 设计目的 |
| :--- | :--- | :--- |
| **运动学与舒适性 `[0..6]`** | `v_end`, `v_mean`, `v_end_minus_des`, `max_abs_a_lon`, `max_abs_a_lat`, `rms_jerk`, `abs_d_end` | 衡量速度跟踪、加减速平稳度与偏离中心线程度 |
| **进展与几何 `[7..11]`** | `delta_s`, `abs_yaw_err_end`, `is_lane_change`, `max_abs_kappa`, `v_end_minus_curv_limit` | 衡量 2s 前进距离、是否换道、弯道超速风险 |
| **交互与安全裕度 `[12..19]`** | `min_dist_all`, `min_ttc_front`, `min_dist_front`, `min_dist_rear_after_lc`, `rel_v_rear_after_lc`, `min_dist_side`, `min_dist_lat_to_lead`, `interaction_flag` | 自车 3-圆包络到障碍物 OBB 的精确表面净距、前车 TTC、换道后车接近速度等 |
| **道路边界与拓扑 `[20..23]`** | `min_dist_left_bound`, `min_dist_right_bound`, `lane_ends_soon_dist`, `d_end_signed_rel` | 贴边裕度、前方断头道距离、换道方向 |

---

## 4. 唯一差异：`rule_lattice` vs `neural_v1` vs `neural_v2` 怎么打分？

三者在 [score_candidates(features, feasible_mask, batch)](src/planners/neural_lattice.py#L77-L89) 处分道扬镳：

### 4.1 `rule_lattice`（手工经验代价公式）
实现位于 [\_compute_rule_scores()](src/planners/lattice_rule.py#L28-L79)。直接用 24 维特征做**线性加权 + 分段二次惩罚**：
- **主要奖励**：`+0.35 * delta_s`（鼓励安全地向前推进，不会在安全窗口停着不动）；
- **主要惩罚**：速度偏离（`-0.30 * |v_end - desired_v|`）、超曲率限速（`-1.50 * v_over_curv`）、高横向加速度/jerk、换道代价（`-0.80 * is_lc`）、低 TTC 平方惩罚（`min_ttc < 3.5s`）、过近距离平方惩罚（`min_dist_all < 4.0m`）以及换道切入时后车距离与接近速度惩罚（`rear_cut_pen`）。
- 不可行轨迹分数直接设为 `-inf`。

### 4.2 `neural_v1`（`MLPTrajectoryScorer`，14,465 参数）
实现位于 [src/models/mlp_scorer.py](src/models/mlp_scorer.py#L8-L80)，推理前先用训练集的 `(feat_mean, feat_std)` 做 Z-score 标准化并截断到 `[-10, 10]`：
1. **逐候选编码**：每条轨迹独立过 2 层 `Linear(->64) + LayerNorm + SiLU + Dropout`，得到隐向量 $h_k \in \mathbb{R}^{64}$；
2. **核心技巧 —— Masked Context Pooling**：仅对 `feasible_mask == True` 的安全候选求平均池化得到全局上下文 $\text{ctx} = \text{mean}_{j \in \text{feasible}}(h_j)$，然后把每条轨迹和均值作差拼接：**$[h_k,\; h_k - \text{ctx}] \in \mathbb{R}^{128}$**；
   - *为什么要做 `h - ctx`？* 如果每条轨迹只看自己打分，模型很难知道“今天整体车速都很慢”还是“旁边有更快更空的一条”。拼接差值后，轻量 MLP 就能做**同帧候选横向对比**。
3. **打分与安全掩码**：过 `head` 输出标量 `logits`，不可行位置强制 `masked_fill(~feasible_mask, -1e9)`。

### 4.3 `neural_v2`（`AttentionTrajectoryScorer`，268,545 参数）
实现位于 [src/models/scene_encoder.py](src/models/scene_encoder.py#L13-L60)：
1. **投影层 `proj`**：`Linear(24 -> 128) + LayerNorm + SiLU`；
2. **Set-Transformer 候选交互**：通过 2 层、4 头的 `TransformerEncoder`（`norm_first=True`, `gelu`），并把 `src_key_padding_mask = ~feasible_mask` 传入注意力层；
   - 相比 V1 只和“全局均值”比较，**V2 允许每一条安全轨迹与同帧其它所有安全轨迹两两直接 Attention 交互**，能更好处理复杂路口/多车道间隙的联合权衡（例如盲测 `DEU_Damme-28_1_T-1` 中 V1 撞车而 V2 通过）。
3. **线性输出头 `head`**：`Linear(128 -> 1)` 得到每条候选分，不可行位置同样填 `-1e9`。

### 4.4 三者核心对比一览

| 维度 | `rule_lattice` | `neural_v1` (`MLPTrajectoryScorer`) | `neural_v2` (`AttentionTrajectoryScorer`) |
| :--- | :--- | :--- | :--- |
| **打分机制** | 手工线性权重 + 二次安全惩罚 | 共享 MLP + 可行集均值对比 `[h, h - ctx]` | 4-Head Self-Attention 候选集两两交互 |
| **可学习参数量** | 0（固定公式） | 14,465（~64 KB） | 268,545（~1.1 MB） |
| **单步闭环耗时 (CPU)** | ~1.8–2.5 ms | ~2.7–4.3 ms | ~2.8–4.1 ms |
| **优点** | 无数据偏置、显式前向推进稳定、零样本 100% 安全 | 极轻量、比纯孤立 MLP 能感知同帧对比 | 全局候选关系建模最强、Oracle 盲测 100% 且均速更高 |
| **局限** | 难以精细拟合复杂人性化驾驶舒适偏好 | 仅看均值聚合，复杂路口易偏保守卡死 | 参数量大，离线 BC 数据不均衡时同样受保守偏置影响 |

---

## 5. `neural_v1` / `neural_v2` 是怎么训出来的？

1. **Pseudo-Ego 数据抽取（[src/data/extract_human.py](src/data/extract_human.py#L56-L248)）**
   - CommonRoad `_T-1` 场景没有自车人类演示轨迹，只有周围真实录制的社会车辆；
   - 代码把每辆合法动态车轮流当成 **Pseudo-Ego**（同时在障碍物集合中剔除它自己 `ego_obs_id`），以该车全轨迹的 80 分位速度作为 `desired_v`；
   - 在当前帧撒出 60 条候选并过 `SafetyShield`，计算每条安全轨迹与该车**真实未来 2.0s 轨迹**的位置误差 $e_k = \text{ADE}_k + 0.5 \cdot \text{FDE}_k$（若最优轨迹误差 `> 2.8m` 则过滤掉，最终从 61 个德国场景抽出 **70,718 帧**，严格按城市/道路前缀 `map_prefix` 切分为 `58,891` 训练 + `11,827` 未见地图验证）。
2. **Soft Listwise Loss（[scripts/train.py](scripts/train.py#L71-L94)）**
   - 不做非黑即白的 One-hot 分类（因为相邻两条好轨迹可能只差 0.2m），而是把误差转成软目标概率分布：
     $$p_k^{\text{target}} = \text{softmax}\left(\frac{-e_k}{\tau}\right) \quad (\text{仅在 } \text{feasible\_mask}=1 \text{ 上计算，}\tau=0.6)$$
   - 用交叉熵/KL 散度让模型输出的 `log_softmax(logits)` 逼近 $p^{\text{target}}$，同时保存训练集的 `feat_mean` / `feat_std` 到 `.pt` checkpoint 中供推理时复用。

---

## 6. 代码阅读推荐路线 & 常见疑问 Q&A

**5 分钟按顺序读代码：**
1. [src/planners/lattice_rule.py](src/planners/lattice_rule.py) — 先看 `step()`、`_plan_from_state()` 和 `_compute_rule_scores()`，建立闭环全貌；
2. [src/planners/neural_lattice.py](src/planners/neural_lattice.py) — 看它如何继承 `RuleLatticePlanner` 并只重写 `score_candidates()`；
3. [src/common/lattice.py](src/common/lattice.py) — 看多项式生成 `generate()` 和 24 维特征 `extract_features()`；
4. [src/common/safety_shield.py](src/common/safety_shield.py) — 看 SAT 碰撞过滤与两级兜底；
5. [src/models/mlp_scorer.py](src/models/mlp_scorer.py) & [src/models/scene_encoder.py](src/models/scene_encoder.py) — 对比 V1 和 V2 的 `forward()`（各仅 60–80 行）；
6. [scripts/train.py](scripts/train.py) — 看 `compute_norm_stats()` 与 `soft_listwise_loss()`。

**初学者常见 3 个疑问：**
- **Q1：为什么神经网络验证集 Top-1 有 90%，实际闭环在个别场景却不如规则稳定？**
  因为离线模仿学习（Behavioral Cloning, BC）受数据分布影响大：当前 61 个德国场景包含大量环岛与拥堵路口，导致 **69.1% 的训练目标末速度 `< 2.0 m/s`**（中位数为 0）。模型学会了“不确定就慢下来”，但在闭环里降速太慢反而会被周边车流包围碰撞（Covariate Shift）；不过在密集城市车流等特定场景中，`neural_v1/v2` 有时也能比保守惩罚更重的规则表现得更流畅。
- **Q2：`fallback_count` (`fb`) 是什么？出现它代表出错了吗？**
  不代表报错。它统计闭环中“60 条常规候选全被 `SafetyShield` 拒掉、触发紧急刹停/最晚碰撞兜底”的次数，通常发生在车辆初态本身就在高速急弯或被极近距离他车逼停的时刻。
- **Q3：如何进一步让 `neural` 稳定超越 `rule`？**
  对 `extract_human.py` 中的静止/极低速样本做下采样以消除低速偏置，并在 `RuleLatticePlanner` 作为教师下做一轮闭环 **DAgger**（在受扰动偏离状态下采集纠偏标签）微调模型。
