# DILLO 本体感知地形识别与步态/滚动自主切换路线图（活文档）

> **最终目标**：仅依靠纯本体感知（IMU 角速度、投影重力、12 维关节状态与历史动作，不依赖视觉 / LiDAR），让 DILLO 在运动中实时感知地面起伏程度，并自主完成 **行走 ↔ 滚动** 的安全切换与闭环控制。
>
> **活文档原则**：初版路线是一组可被实验推翻的假设，而非固定不变的圣经。后续每当仿真或实机实验证伪某个前提时，直接修改对应阶段的 `[~]` 标注并在文末「路线变更日志」记录原因与改道方案。

---

## 1. 状态标注图例（供后续直接打标）

- `[x]` **已完成 / 已验证通过**
- `[/]` **进行中**（需在备注栏附运行目录、GPU/PID 与最新指标）
- `[ ]` **待开始**
- `[?]` **待验证 / 存在疑点**（需先做轻量验证再投入大规模训练）
- `[~]` **已废弃或改道**（保留划掉记录并在 §5 说明为什么换路）

---

## 2. 总体系统框架与候选技术路线

### 2.1 默认主线架构（分层架构：本体估计 + 迟滞状态机 + 四底层策略）

```text
  36×20 本体感知历史（50 Hz，0.4 s 滑窗：角速度 + 投影重力 + 关节偏置 + 上一动作）
          │
          ├──────────────────────────────────────────────────────────┐
          ▼                                                          ▼
  [地形起伏 / 可滚性估计器]                                  [四底层运动策略]
   - Stage 3A：纯物理特征基线（IMU 冲击/倾角方差/跟踪残差）     1. Walk（全向 + 起伏适应）
   - Stage 3B：轻量化 36×20 神经网络（含领域随机化与噪声）     2. Stand→Roll（控制起滚初速）
          │                                                    3. Continuous Roll（可控减速+小幅外展转向）
          ▼                                                    4. Roll→Stand（安全减速后展开起立）
  [防抖迟滞切换状态机（Hysteresis + 最短驻留 + 减速联锁）] ─────────────┘
```

### 2.2 刻意保留的备选路线（随时可切换）

| 决策点 | 主线默认方案 | 备选方案（若主线受阻时切换） |
|---|---|---|
| **起伏感知形式** | 先用可解释物理特征（3A），再换学习型 `36×20` 估计器（3B） | 若 3A 在真实复合地形上足够稳健且可调参，可长期保留 3A 或采用「3A 特征 + 3B 小网络」混合 |
| **滚动遇起伏如何切换** | 检测起伏 → 先发减速指令降至 `0.35–0.45 m/s` → 进切换窗口触发 `Roll→Stand` | 若起伏太大来不及减速，改走「高俯仰/冲击紧急直接展开（pitch hot-switch）」或急停抱死后再起立 |
| **起伏行走训练起点** | 平地全向 `Walk V4` 收敛后 → 开启 `deploy_terrain.py` 崎岖地形渐进微调 | 若微调步态固化、抬腿高度不够，改为直接从混合起伏高度场（含 0–40 mm）冷启动训练 |
| **滚动抗起伏策略** | 持续滚动在平地及微起伏训练，依赖切回行走通过大起伏 | 若实际场景要求滚过小坎而不频繁切换，再加专门的抗扰动微起伏滚动微调 |

---

## 3. 分阶段目标、任务清单与验收门槛

### Stage 0：底层四策略与高速凸包仿真闭环（当前进行中，与 Stage 1 并行）

**阶段目标**：在平地上跑通低延迟、高仿真保真度且命令空间对齐的四套底层策略，为后续地形适应和切换打下可控动作基础。

- `[x]` **碰撞体减面提速**：建立等误差 9 凸包碰撞模型 `rollingquad_2_abd10_convex` + `cg12_dt2`（2,048 顶点、0.90 mm RMSE、35,287 env/s，为后续高度场起伏地形碰撞提供必要算力冗余；见 `dillo_mjx/deploy_terrain.py` 中对 MJX 高度场-凸包中间量的说明）。
- `[x]` **策略能力同步升级**：完成代码同步（`db37ef0` / `885aa0c` / `60a0ff8`），加入 `Stand→Roll` 仅 capture 后超速惩罚（`0.72 m/s`）、滚动小幅外展转向（`--abduction-action-scale 0.07`）、`collect_cem_startup_data.py` 几何/配置扩展。
- `[x]` **全向行走 V4 收敛完毕（`deploy_walk_v4_mixed_h100_v1` + `v2`）**：`v1` 在 `133.7M–155.98M` 步突破站立停滞后，于 `dillo` GPU 0–1 从 `v1/000155975680.bin` 续训 `100.27M` 步完成 `v2`（耗时 `55.2 min`，`best_step=66,846,720`）；`0.10/0.30/0.60 m/s` 固定评估达 `+0.086/+0.340/+0.666 m/s`、`100%` 存活，已导出 `results/deploy_walk_v4_mixed_h100_v2/policy_best.json`。
- `[~]` **Stand→Roll v2/v3/v4/v5 纯 RL 从站立冷起滚探索（改由 `slightly_open` + `cem_crouch` 接管）**：`slightly_open` 已通过并导出（`98.4%` capture / `96.9%` insurance，`results/stand_to_roll_convex_v3/slightly_open_rtneural.json`），但向 `crouch→semi_stand→full_stand` 外推时，低 LR/限速冻结（`v3` `crouch` 峰值 `42.2%`）与高 LR+高 updates/batch 引起窄分布 KL 爆炸（`v4a/b` `KL=13.6/55.3`）、中 LR 无先验探索崩塌（`v5` `crouch` 跌回 `0%`）；Stage 4 改道验证 `0.36s` 平滑收拢至 `compact` + CEM 对称起滚振荡器（`cem_crouch`），可稳定达到 `wy = 5.66 rad/s` 并无缝移交持续滚动 PPO。
- `[x]` **持续滚动 DR-PPO 训练（`rolling_convex_v6_dr_ppo`）**：已完成 `32.11M` 步并导出 `student_rtneural.json`（CPU 平地闭环 100% 存活、均速 `0.507 m/s`；DR 评估最终 `66.4%` 成功 / `0.0%` 失败；固定集最佳为 `step=0` `85.9%` 成功，32M 步受小幅外展初始横向飘移影响固定集 `75.0%`）。
- `[x]` **Roll→Stand `deploy_dr` 训练与导出（`roll_to_stand_convex_v1`）**：`brake_full` (`guided_hold_robust`, `deploy_dr`) 在 `21.23M` 步达到 **100.0% 成功 / 0.0% 失败**（`tilt 3.69°`、`3.57 s` 稳定），已通过 `export_transition_rtneural --runtime pitch_hot_switch` 导出 `results/roll_to_stand_convex_v1/brake_full/policy_rtneural.json`。
- `[x]` **平地四策略串联全流程验证**：用 `scripts/simulate_rolling_policy_sequence.py` 修复 `remap()` 兼容小幅外展角度范围（`f6c6b95`）并在 `results/stage0_sequence_convex_v1` 跑通 `Stand → Stand→Roll (slightly_open) → Continuous Roll (v6_dr_ppo) → Roll→Stand (brake_full) → Stand` 全链路，实现 `sequence_completed=True`、`stand_success=True`（稳定站立持续 `4.06 s`）。

**Stage 0 验收门槛**：平地全链条切换成功率 ≥ 90%；滚动可稳定减速到 `≤ 0.45 m/s` 且支持左/右可控转向；全向行走站立/前进/后退/侧移/原地转向均稳定不倒。

---

### Stage 1：起伏地形物理边界标定（当前可同步启动，与 Stage 0 并行）

**阶段目标**：用定量实验摸清当前车体结构在**多大起伏（幅值 / 波长 / 坡度）下必须行走、多大起伏内适合滚动**，以及两种模态在 `36×20` 本体信号上是否真能把地形区分开。

> **并行推进方式（无需等 Stage 0 全部收敛）**：
> - 先利用本地 CPU / `dillo` 的 192 vCPU（不抢占 GPU 0–3 上正在跑的 3 个训练任务）搭建并单元测试统一起伏/坡道评估基准与 `36×20` 本体特征记录器；
> - 先用已有基线权重（如 `rolling_decel_v5_dagger` 及 Stage 0 训练过程中保存的中间 checkpoint）做首轮物理边界与特征可分性预扫频，待 Stage 0 最终策略产出于后再复跑一遍标定精确阈值。

- `[x]` **搭建统一起伏测试场基准**：已实现并验证 [benchmark_terrain_boundary.py](../scripts/benchmark_terrain_boundary.py)（含 `rough` `0–40 mm`、`k=1/4` 平滑阶与 `slope` `3°/6°/10°` 连续坡道，`cg12_dt2` 50 Hz 闭环 + 纯 `36×20` 特征 ROC-AUC 计算；单元测试 `tests/test_terrain_boundary.py` 3/3 通过）。
- `[x]` **首轮双模态地形边界预扫频（CPU 112 回合）**：已基于既有部署行走策略（`deploy_exports/000176168960/rollingquad_2_deploy_000176168960.json`）与本轮凸包滚动策略（`results/rolling_convex_v6_dr_ppo/student_rtneural.json`）跑完首轮扫频，产出 `results/stage1_terrain_boundary_v1/boundary_summary.md`：
  - **平地/微起伏区（`0–10 mm`）— 滚动绝对优势区**：滚动均速 `0.507 → 0.499 m/s`、能耗 `2.23 → 2.54 τ²/m`；行走均速 `0.368 → 0.367 m/s`、能耗 `5.16 → 5.18 τ²/m`（滚动快 ~36%，能耗约减半）。
  - **过渡灰区（`20 mm`）**：滚动均速降至 `0.446 m/s`（`k=1`）、能耗升至 `3.41 τ²/m`，且横向重力抖动 `gravity_jitter` 翻倍（`0.0047 → 0.0099`）。
  - **必须行走区（`≥30 mm` 颠簸或 `≥3°` 上坡）**：
    - `rough 30 mm (k=1)` 时滚动均速跌至 `0.192 m/s`、能耗飙升至 `20.89 τ²/m`（9.4×），`40 mm` 彻底卡滞到 `0.112 m/s`；
    - `slope 3° / 6° / 10°` 上坡时滚动均速分别为 `0.070 / 0.001 / 0.000 m/s`（6° 以上完全爬不动），而行走全程 `100%` 存活（`0.308 / 0.253 / 0.182 m/s`）。
- `[x]` **可滚性边界表与本体可分性验证（关键发现）**：
  - **行走态**：`gyro_hf_rms`、`gravity_jitter`、`joint_track_res` 在 `0 mm vs ≥10/20/30 mm` 上均达到 **`ROC-AUC = 1.000`**。
  - **滚动态**：发现单调抖动指标在卡死后会下降（`30–40 mm` 卡住不动时 `gyro_hf_rms` 反降至 `0.053`，导致正向 AUC < 0.5）；因此滚动态检测必须拆成**双信号**——轻中度颠簸期看 `gravity_jitter` / `joint_track_res`（`10–20 mm` AUC `0.793 / 0.762`），大坎/上坡卡滞期看 **滚转角速度/前进速度掉速残差**（反向完全可分）。
- `[x]` **Stage 0 最终策略复跑标定（`results/stage1_terrain_boundary_v2`）**：已使用全向收敛版 `deploy_walk_v4_mixed_h100_v2/policy_best.json` 与 `rolling_convex_v6_dr_ppo/student_rtneural.json` 完成 112 回合双模态复测：
  - 新版全向 Walk 在 `0–40 mm` rough（`k=1`）保持 **`100%` 存活**（均速 `0.545 → 0.492 m/s`，能耗 `6.14 → 6.90 τ²/m`），在 `3°/6°/10°` 坡道同样 **`100%` 存活**（`0.326 / 0.144 / 0.079 m/s`）。
  - Walk 纯本体 `gravity_jitter` 在 `flat_vs_ge_10/20/30mm` 均达到 **`ROC-AUC = 1.000`**，与旧版一致；交叉边界确认为：`0–10 mm` 滚更省力（`2.23–2.54` vs `6.14–6.18 τ²/m`）、`20 mm` 为过渡灰区、`≥30 mm` 或 `≥3°` 坡道滚动卡滞而行走稳健通过。

**Stage 1 验收门槛**：产出量化的《DILLO 起伏地形物理边界报告》；确认存在清晰的“低起伏滚动更省力更快、高起伏滚动失稳而行走通过”的交叉边界，且边界两侧在本体时序上可分（AUC ≥ 0.85 或清晰阈值分离）。

---

### Stage 2：起伏地形下的双模态运动适应与缓冲能力

**阶段目标**：让行走能在目标起伏地面稳健通过，同时让滚动在**刚踩上起伏地面的 1–2 秒内不会瞬间翻车**，给上层识别和减速切换留出安全缓冲时间。

- `[x]` **行走崎岖地形适应（`foot-spheres` 提速与陡坡突破）**：原 raw-STL + 高度场 Run（`results/stage2_walk_rough35_v1`，PID `2792442`）在 `step=0` 后停滞 2 小时无进展，已终止并改用 `dillo_mjx/walking_deploy_v2.py` 暴露的 `--collision-model foot-spheres`（`a8d6c28`）续训 **60M 步仅用 31.5 分钟**（`results/stage2_walk_rough35_fs_v1`，`57,263 training/sps`，提速 **>50×**）。在完整凸包 CPU MuJoCo 上实测对比（`results/stage2_walk_rough35_fs_eval_48m` vs `stage1_terrain_boundary_v2`）：
  - `policy_48m.json` 在 `0–40 mm` rough 上速度零衰减（`0.398–0.408 m/s`、`100%` 存活），并在 `6°/10°` 陡坡上实现 **`0.346 / 0.239 m/s`**（比平地 Walk V4 的 `0.144 / 0.079 m/s` **快 2.4×–3.0×**，能耗由 `12.43 / 16.18` 降至 `9.40 / 12.99 τ²/m`），`joint_diff_std ROC-AUC = 1.000`；
  - 但在平地↔`35 mm` 颠簸复合赛道（Stage 3A / Stage 4）上，平地 Walk V4（`policy_best.json`）+ Stage 3B `v1` 均速更快（`30 mm` `0.517` vs `0.407 m/s`）、能耗更低（`6.45` vs `7.26 τ²/m`），且 `walk_rough30_to_flat` 切回检出率 `100%`（即使用 `policy_48m` 重训的 Stage 3B `v2` 离线验证达 `AUC = 0.9442`，其在 11 s 条带上仍为 `0%`），故 Stage 4 继续以平地 Walk V4 + Stage 3B `v1` 为主线，同时保留 `policy_48m.json` 作为陡坡专项候选。
- `[ ]` **滚动“遭遇起伏时的抗失稳”验证与微调**：
  - `[?]` 先零微调直接测 Stage 0 `Rolling DR-PPO` 在「平地高速冲入起伏区」时能撑几秒才触发轴倾覆或侧移失败。
  - 若撑不足以完成 `0.75 → 0.40 m/s` 减速，则在领域随机化中加入轻微高度扰动/小凸起并继续 DR-PPO 微调，换取 1.5–2 秒安全刹车窗口。
- `[ ]` **起滚 / 起立动作对微起伏的鲁棒性评估**：验证 `Stand→Roll` 与 `Roll→Stand` 在局部地面不平（±10 mm / 小坡度）上的成功率；必要时补充微起伏快照做针对性微调。

**Stage 2 验收门槛**：全向行走在目标起伏上限通过率 ≥ 90%；滚动从平坦路面闯入起伏区时，在触发物理切换保护前不瞬间翻车（缓冲生存率 ≥ 95% 直到降速进入安全展开窗口）。

---

### Stage 3：本体感知地面起伏估计器（先启发式基线，后学习型估计器）

**阶段目标**：建立一个只读 `36×20` 本体观测（和当前运动模式标签 `mode ∈ {WALK, ROLL}`）的在线地面粗糙度/可滚性估计模块，支持独立离线与闭环验证。

> 注意：**行走态**与**滚动态**下本体信号对地面起伏的响应机理完全不同，因此估计器必须分模态或显式输入当前模态，不能把一套阈值硬套两种状态。

- `[x]` **Stage 3A — 物理启发式基线（零训练快速闭环）**：
  - 已实现 [terrain_detector_3d.py](../dillo_mjx/terrain_detector_3d.py)（含 `ProprioceptiveTerrainDetector` 与 `ModeSwitchStateMachine`）及多区过渡评测脚本 [benchmark_stage3a_detector.py](../scripts/benchmark_stage3a_detector.py)（单元测试 `tests/test_terrain_detector.py` 与 `tests/test_terrain_boundary.py` 6/6 通过）。
  - 在 `results/stage3a_detector_v3`（5 场景 × 4 种子 = 20 回合 CPU 评测）实测结果：
    - **滚动态**：`roll_flat_control` **0% 误报**；`roll_flat_to_rough30` **0% 误报 / 100% 检出**（延迟 `2.03 s`，检出时 **100% 存活**）；`roll_flat_to_slope6` **100% 检出**（延迟 `1.31 s`，检出时 **100% 存活**；`50%` pre-zone 触发源自车壳先于质心触坡）。
    - **行走态（暴露启发式阈值局限，直接支撑 Stage 3B 必要性）**：`walk_rough30_to_flat` 达到 **100% 检出平地恢复**（延迟 `1.51 s`），但降低平地确认门槛后 `walk_rough30_control` 在随机起伏地形的局部小平斑处出现 **75% 误判为平地**。说明单纯 0.6 s 局部二维阈值无法兼顾“快速回到滚动”与“屏蔽起伏带内局部小平斑”，需由 **Stage 3B 学习型时序估计器**解决。
- `[x]` **Stage 3B — 学习型 `36×20` 地形起伏估计器**：
  - 已实现 [collect_terrain_estimator_data.py](../scripts/collect_terrain_estimator_data.py) 与 [train_terrain_estimator.py](../scripts/train_terrain_estimator.py)，并在 `dillo` GPU 3 基于 `240` 回合 / `48,000` 样本（Walk `25,200` + Roll `22,800`）训练 `723→128→64→2` MLP（`results/stage3b_terrain_estimator/terrain_estimator.json`）：
    - 独立验证集（`epoch=13`）：**`overall_auc = 0.9410`**、**`walk_auc = 0.9702`**、**`roll_auc = 0.9108`**、**`rough_mm_rmse = 8.17 mm`**。
  - 在 `results/stage3b_detector_eval_v2`（接入 `LearnedTerrainEstimator` 的 20 回合多区过渡 CPU 闭环复测）：
    - **完全消除 Stage 3A 行走平斑误报**：`walk_rough30_control` **0% 误报**，`walk_rough30_to_flat` **0% 误报 / 100% 检出**（延迟 **`0.65 s`**，检出时 **100% 存活**）；
    - **滚动态**：`roll_flat_control` **0% 误报**，`roll_flat_to_rough30` **0% 误报 / 100% 检出**（延迟 **`0.80 s`**，**100% 存活**），`roll_flat_to_slope6` **100% 检出**（延迟 **`0.96 s`**，**100% 存活**，`25%` 源于车壳先触坡的 pre-zone 检出）。

**Stage 3 验收门槛**：独立测试集（含不同质量/摩擦/PD 偏置与传感器噪声）下，从进入新地形到估计器跨越阈值触发报警的平均延迟 `≤ 0.4–0.8 s`，平地误报率 `≤ 2%`。

---

### Stage 4：带迟滞保护的模式切换状态机与复合地形闭环

**阶段目标**：把感知器与四个底层策略连成真正自主的闭环系统，并在「平地 ↔ 起伏地」复合赛道上对比验证自主切换的收益。

- `[x]` **实现安全切换状态机**：已在 [terrain_detector_3d.py](../dillo_mjx/terrain_detector_3d.py) 实现 `ModeSwitchStateMachine`（含 `2.5 s` 最短驻留时间、连续确认计数、减速联锁与 `ROLL_TO_STAND` 俯仰角热切换窗口 `±6°`）。
- `[x]` **复合地形赛道消融对比评测 — Stage 4 `v2` 闭环突破（`results/stage4_autonomous_switching_v2` & `v2_8seeds`）**：
  - **`r2s_failed` 根因定位与排除**：对 `v1`（`50%` 完赛、`3/8 r2s_failed` + `1/8 lateral`）的逐帧轨迹诊断确认，原 `upright_fallback` / `wait` 超时在机器**滞停于颠簸并向后倾仰（`pitch = +70°..+112°`、`wy ≈ -0.8..+0.4 rad/s`）**时强行踢腿，导致车体向后反扣呈“乌龟翻”状态（`tilt = 150°–179°`）直至超时；此外同步验证了凸包 `Roll→Stand` 直接叠加高度场训练（`roll_to_stand_rough_v1/v2b`）在 MJX 超过 27 min 未完成单轮 epoch，以及无地面穿透抬升的平地高扰动微调（`roll_to_stand_perturbed_convex_v1`，20.8 min，`75.0%` eval 未过 80% 门槛，Stage 4 跌至 `0%/25%`）。
  - **物理安全起立门控 + CEM 自扶正（`f78acfb`）**：在 `benchmark_stage4_autonomous_switching.py` 中接入（1）仅当进入动量窗（`|pitch - 90°| ≤ 8°` 且 `wy ≥ 2.8 rad/s`）或接近直立（`|pitch| ≤ 45°` 且 `|wy| ≤ 3.0`）时触发 `Roll→Stand`；（2）以 `0.55 m/s` 维持滚动过坎，若滞停或展腿 `1.2 s` 后发生 `tilt > 95°` 仰翻则触发 **`SELF_RIGHT_RETRY`**（调用高速 CEM 滚翻自扶正，最多 2 次）；（3）行走态增加中线归位纠偏（`desired_hdg = clip(-0.25*y, -0.45, 0.45)`）。
  - **4 种子对标消融（`results/stage4_autonomous_switching_v2`，24 回合）**：`r2s_failed` 与 `lateral` 均降至 **`0/8`**；`auto_switch` 双赛道达到 **`100%` 存活率（8/8）与 `75%` 完赛率**（`roll_first` 均耗 **`4.67` vs `6.25 τ²/m`** 降耗 **`25.3%`**；`walk_first` `5.90` vs `6.30 τ²/m`），其中 `roll_first 401` 触发 1 次自扶正重试后成功起立。
  - **8 种子扩展泛化压力测试（`results/stage4_autonomous_switching_v2_8seeds`，48 回合，含未见地形种子 `404–407`）**：
    - **`auto_switch` 16 回合总计**：**`0 / 16` 次 `r2s_failed`**，**`93.8%` 存活率**（`roll_first 88%`、`walk_first 100%`，仅 `roll_first 406` 发生 1 次 `roll_tip`），**`75%` 完赛率**（双赛道均为 `6/8`，`walk_first` 下 `roll_only` 为 `0%`）；
    - **`roll_first` 能耗优势**：全样本均值 **`4.90` vs `6.25 τ²/m`**（降耗 **`21.6%`**），6 个完赛种子均值 **`4.20 τ²/m`**（降耗 **`32.8%`**）；`walk_first seed=404` 在触发 1 次 `SELF_RIGHT_RETRY` 后完成 16 次切换并以 `5.26 τ²/m` 跑完全程 `14.51 m`。

**Stage 4 验收门槛**：在复合地形上自主切换系统完成率 **显著高于** 全程滚动（后者在起伏区应大量失败），且整体通行速度/能耗明显优于全程行走，无无意义乒乓震荡切换。

---

### Stage 5：Sim-to-Real 部署导出与实机验证

**阶段目标**：将四策略与感知/切换器统一导出到实机运行时（RTNeural / ONNX），完成真机典型地面过渡测试。

- `[ ]` **全栈模型导出与端侧推理对齐**：使用现有导出工具（`export_rtneural.py`、`export_stand_to_roll_student.py`、`prepare_rolling_hardware_export.py`、`export_transition_rtneural.py`）并扩展地形估计器与状态机接口，对齐 `50 Hz` 实机观测缓冲与关节映射。
- `[ ]` **实机离线日志回放标定**：实机分别在硬质地板与模拟起伏地面跑几段开环/遥控行走与滚动日志，用实机真实 IMU/关节噪声微调估计器阈值或补充真机噪声校准。
- `[ ]` **实机场景分级闭环测试**：硬质平地 ↔ 减速带/凹凸地垫/草地过渡测试，先慢速单次切换验收，再跑连续往返多区切换。

---

## 4. 关键高风险假设与改道预案（随时对照推翻）

| 编号 | 当前路线隐含假设 | 如何尽早验证（在哪步测） | 如果证伪，如何改道 |
|---|---|---|---|
| **H1** | 行走和滚动下，纯本体信号能足够早地区分「可滚路面」与「会绊倒滚动的起伏路面」 | Stage 1 扫描后直接绘制双模态 `36×20` 特征可分性与 ROC | 引入步态相位对齐残差、足端接触事件估计算子；若物理上无法在撞坎前提前区分，则接受“撞上首坎后快速急停切行走”，重点强化 Stage 2 的耐撞缓冲 |
| **H2** | 滚动发现前方地面变颠簸后，仍有时间先减速到 `≤0.45 m/s` 再 `Roll→Stand` | Stage 2 实测高速滚动闯入起伏区后的存活时长 | 缩短减速时间或训练带“带速展开”的应急 `Roll→Stand` 分支；极端情况可先切入短时抱死制动再起立 |
| **H3** | 平地 `Stand→Roll` 与 `Roll→Stand` 能容忍过渡区少量不平整 | Stage 2 微起伏点评估两个过渡策略 | 将 `deploy_terrain` 微起伏引入两个过渡策略的微调阶段，要求状态机仅在确认持续平坦后才允许 `Stand→Roll` |
| **H4** | 从平地全向行走迁移到崎岖地形比从零训崎岖地形更好 | Stage 2 对比微调 vs 重新训练前 30M 步 | 若微调步态抬腿幅度受平地局部最优限制、经常蹭脚绊倒，立刻改道提高足端离地高度奖励并从崎岖地形混合训练 |
| **H5** | 实机 IMU/关节噪声特性与仿真 DR 模型接近 | Stage 5 实机回放标定 | 使用实机采集的平地/垫子噪声重新校准 Stage 3 阈值或做轻量域自适应（sim+real 混合微调） |

---

## 5. 实验进度标注表与路线变更日志

### 5.1 活跃/历史任务台账（可直接追加/修改状态）

| 日期 | 阶段 | 状态 | 实验/产物标识 | 关键参数与备注 | 当前结论 |
|---|---|---|---|---|---|
| 2026-12-09 | Stage 0 | `[x]` | `rollingquad_2_abd10_convex` + `cg12_dt2` (`db37ef0`) | 9 凸包 2,048 顶点，0.90 mm RMSE，35,287 env/s | 验证通过，作为后续地形仿真基础模型 |
| 2026-12-09 | Stage 0 | `[x]` | `results/deploy_walk_v4_mixed_h100_v2` | 从 `v1` 续训 `100.27M` 步完成（`best_step=66.85M`，耗时 `55.2 min`） | 已导出 `policy_best.json`；`0.1/0.3/0.6` 分别 `+0.086/+0.340/+0.666 m/s`，100% 存活 |
| 2026-12-09 | Stage 0 | `[x]` | `results/stand_to_roll_convex_v3/slightly_open_rtneural.json` + `cem_crouch` | `slightly_open` 98.4% Capture / 96.9% Ins；`v3/v4/v5` 向 `full_stand` 纯 RL 均未过关 | 与 `0.36 s crouch + CEM` 对称振荡器组合实现 `5.66 rad/s` 稳定交接 |
| 2026-12-09 | Stage 0 | `[x]` | `results/stage0_sequence_convex_v1` | CPU 闭环平地四策略串联（修复 `remap` 外展裁剪 `f6c6b95`） | `sequence_completed=True`、`stand_success=True`（稳定站立 `4.06 s`） |
| 2026-12-09 | Stage 0 | `[x]` | `results/rolling_convex_v6_dr_ppo` | `student_rtneural.json`（32.11M 步完成），`abduction_action_scale=0.07` | 已完成；CPU 平地 100% 存活、0.507 m/s |
| 2026-12-09 | Stage 0 | `[x]` | `results/roll_to_stand_convex_v1` | `brake_full` (`guided_hold_robust`, `deploy_dr`) 21.23M 步 | **100.0% 成功 / 0.0% 失败**；已导出 `policy_rtneural.json` |
| 2026-12-09 | Stage 1 | `[x]` | `results/stage1_terrain_boundary_v1` & `v2` | CPU 112 回合双模态扫频（含新版 Walk V4 `v2`） | 新版 Walk 全地形 `100%` 存活；Walk `gravity_jitter` AUC=1.000；明确 `0–10mm` 滚、`≥30mm`/`≥3°` 走 |
| 2026-12-09 | Stage 2 | `[~]` | `results/stage2_walk_rough35_v1` | 原 raw-STL + 高度场（PID `2792442`） | `step=0` 后停滞 2h，已终止并由 `foot-spheres` 方案替代 |
| 2026-12-09 | Stage 2 | `[x]` | `results/stage2_walk_rough35_fs_v1` (`policy_48m.json`) | `--collision-model foot-spheres` + `35 mm` 60M 步 | **31.5 min 完成（50× 提速）**；`0–40 mm` 均速恒定 `0.40 m/s`，`6°/10°` 陡坡快 **2.4×/3.0×** |
| 2026-12-09 | Stage 2 | `[~]` | `results/roll_to_stand_rough_v1/v2b` & `perturbed_convex_v1` | 凸包×高度场 / ±0.45 rad 无抬升扰动微调 | 凸包×高度场单轮 >27 min 卡滞；无抬升扰动 eval `75.0%` 未达标并降低 Stage 4 表现，已弃用 |
| 2026-12-09 | Stage 3A | `[x]` | `results/stage3a_detector_v3` | 在线启发式检测器 + 状态机（20 回合多区过渡 CPU 评测） | 滚动平地 0% 误报、遇 30mm/6° 100% 检出；行走粗糙平斑易误判，推动 Stage 3B |
| 2026-12-09 | Stage 3B | `[x]` | `results/stage3b_terrain_estimator/terrain_estimator.json` & `detector_eval_v2` | 240 回合 / 48k 样本训练 `723→128→64→2` MLP + 20 回合闭环复测（含 `v2` on `policy_48m`） | 主线（Walk V4）**AUC 0.9410**、闭环 **0% 误报 / 100% 检出（0.65–0.96 s）**；`policy_48m` 版 `v2` 离线 AUC 0.9442 但 11 s 条带 Walk 回平检出 0% |
| 2026-12-09 | Stage 4 | `[x]` | `results/stage4_autonomous_switching_v2` & `v2_8seeds` | 物理安全 `Roll→Stand` 门控 + CEM 自扶正 + 行走中线纠偏（24 + 48 回合） | **`r2s_failed` 16/16 清零**；8 种子扩展测试 **`93.8%` 存活 / `75%` 完赛**，`roll_first` 完赛降耗 **32.8%** |
| 2026-12-12 | Stage 0/2 | `[x]` | `Walk V8` + `Stand-to-Roll V6` + `Roll V7` + `Roll-to-Stand V1` | PLL `SE(2)` IK 质心稳态行走（115.3M 步）、全速域对称转向/下坡制动滚动、纯 RL 对称零偏航起滚 | `Walk V8` 躯干 `\|ω_xy\|` 降 **65.7%–80.0%**；`S2R V6` 静态偏航 **-0.04°**、8 相位 **100%** 捕获；移除 `cem_crouch` 外部时钟依赖 |
| 2026-12-12 | Stage 3B | `[x]` | `Terrain Estimator V4` (`723→256→128→4`) | 410 回合 / 79,452 窗口因果接触坡度 + 粗糙度双头离散分类训练 | 离散上下坡三分类准确率 **96.28%**（行走 **97.39%** / 滚动 **95.38%**，上下坡反向误判 **0 例**），滚动粗糙度 AUC **0.897** |
| 2026-12-12 | Stage 4 | `[x]` | `results/stage4_final_v8`（4 赛道 × 3 策略 × 4 种子 = 48 回合） | 纯四神经网络原语 + `Estimator V4` + 捕获域门控与凹谷势能守恒相位推进 | 4 类复合赛道（含 `+6°` 坡道与坡道+乱石复合赛道）**100% (16/16) 完赛与存活**；`roll_first` 提速 **+47.3%** / 降耗 **-32.4%**，`slope_test` 提速 **+21.7%** / 降耗 **-20.2%**（纯滚动 0% 卡死） |

### 5.2 路线变更日志（Changelog）

| 版本 / 日期 | 变更前做法 | 变更后做法 | 原因与触发证据 |
|---|---|---|---|
| `v0.1` (2026-12-09) | 初版直接将 Stage 0 的 `Stand→Roll` 跑在 `rolling_orbit`（`lr=2e-5`） | 改用 `--static-curriculum`（采集 `startup_bc` + `lr=3e-6`） | `stand_to_roll_convex_v1` 在 `rolling_orbit` 655k 步因 `KL=9.073` 中止，切换为已验证的静态课程路线后 `bc` 与 `compact` 闭环一次通过 |
| `v0.2` (2026-12-09) | 原计划先串行完成 Stage 0 全链条再去搭建和标定 Stage 1 | Stage 0 未完成项（训练收敛、`Roll→Stand`、平地串联）与 Stage 1 改为**并行推进** | `dillo` GPU 0–3 正满载运行，可同步在 CPU 侧先搭好起伏测试场并用既有/中间权重做首轮边界与特征可分性预检，缩短研发周期 |
| `v0.3` (2026-12-09) | Stage 3 滚动态检测设想仅依赖高频抖动类指标（如 `gyro_hf_rms`） | 滚动态改为**「轻颠簸 `gravity_jitter` + 遇坎/上坡掉速残差」双信号联合判定** | Stage 1 实测滚动在 `30–40 mm` 及 `≥3°` 坡度卡滞后 `gyro_hf_rms` 不升反降（`0.144 → 0.053`），仅看抖动会把大坎漏检为“平稳”，必须加上速度/角速度掉速判据 |
| `v0.4` (2026-12-09) | `Stand→Roll v2` 使用 `h200` `3M–6M` 步 + `symmetry_reward=0.05`；`Walk V4` 从 `111M` 时拟考虑重训 | `Stand→Roll v3` 改回 `preset=4090`、`lr=5e-6`、`symmetry=0.0`、每段 `1M–1.5M` 步；`Walk V4` 保留后期突破并从 `155.98M` 续训 | `v2` 在长步数下靠不完成一圈拖满 500 步刷对称/生存奖励导致保险掉至 `18.8%`；`Walk V4` 在 `133.7M+` 自行突破停滞（`+0.404 / +0.680 m/s`），续训远优于冷启重训 |
| `v0.5` (2026-12-09) | 原计划用单一纯 RL `Stand→Roll full_stand` 策略直接完成 `Walk→Roll` 切换，且仅凭 Stage 3A 启发式阈值切换 | ① `remap()` 兼容小幅外展角度空间（`f6c6b95`），Stage 4 启用 **`cem_crouch`（`0.36 s` 收拢 + CEM 对称振荡器）** 达成 `5.66 rad/s` 热交接；② Stage 3B 学习型 MLP 替代行走态单阈值启发式；③ Stage 4 收紧 `Roll→Stand` 热切窗为 `pitch ±6°`、`wy ≥ 2.5 rad/s` | `v3/v4/v5` 纯 RL 在 `crouch→full_stand` 出现 KL 爆炸或零捕获停滞，且热切时带 `0.60 m/s` 行走初速无法直接滚起；Stage 3B MLP 将行走平斑误报从 `75%` 降至 **`0%`**；Stage 4 实测揭示下一步瓶颈在 **颠簸面 `Roll→Stand` 微调（H3）** 与 **Walk 切换至凸包 XML 训练** |
| `v0.6` (2026-12-09) | ① Rough Walk 直接在 raw-STL 叠加高度场续训；② 认为 `r2s_failed` 只能靠在高度场/大幅初始倾角扰动上重训 `Roll→Stand` 解决 | ① Walk 暴露 `--collision-model foot-spheres`（`a8d6c28`），31.5 min 完成 60M 步并零样本迁移凸包 CPU（`policy_48m.json`）；② 保留平地 Walk V4 + Stage 3B `v1` 用于复合平/颠簸切换；③ Stage 4 改为 **物理安全 `Roll→Stand` 触发门控（动量窗 `±8° & wy≥2.8` 或直立 `±45°`）+ 滞停/反扣 CEM 自扶正 + 行走中线纠偏（`f78acfb`）** | raw-STL 2h 零进展，`foot-spheres` 提速 **>50×** 且 `policy_48m` 陡坡提速 **2.4×–3.0×**；凸包×高度场 `Roll→Stand` 单轮 >27 min 卡滞且无抬升扰动微调在 `±0.45 rad` 出现碰撞穿模降至 `75%`；日志定位 `r2s_failed` 真因是“滞停后仰 `+70°..+112°` 强行踢腿致反扣”，门控+自扶正将 `r2s_failed` 从 `3/8` 降至 **`0/16`**，8 种子存活率升至 **`93.8%` / 完赛 `75%`** |
| `v0.7` (2026-12-12) | ① 行走高频躯干抖动、滚动高速转向掉速、`Stand→Roll` 依赖 `cem_crouch` 外部振荡器；② 地形估计器回归连续坡角且在坡脚加速区存在伪上坡误报 | ① 完成 **`Walk V8`**（PLL 锁相 IK + 整机质心/躯干阻尼）、**`Roll V7`**（全速域对称转向 + 下坡再生制动）与 **`Stand-to-Roll V6`**（纯 RL 对称零偏航起滚），全部统一至 `720→12` 零外部时钟接口；② 升级 **`Terrain Estimator V4`** 为粗糙度 + 因果接触三分类上下坡双头离散分类器（`96.28%` 准确率）并引入凹谷势能守恒相位推进 | 四类 14.5 m 复合赛道（`roll_first`、`walk_first`、`slope_test`、`composite_slope_rough`）闭环终验达到 **`100% (16/16)` 完赛率与存活率**，下坡自动降速再生制动稳健通过，彻底消除外部 CEM 时钟依赖与坡脚伪切换 |
