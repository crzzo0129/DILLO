<div align="center">

# DILLO: Proprioceptive Bimodal Walking-Rolling Quadruped

**纯本体感知四足-滚动双模态运动控制与复合地形自主切换系统**

[![MuJoCo / MJX](https://img.shields.io/badge/Physics-MuJoCo%203%20%2F%20MJX-0ea5e9?style=flat-square)](https://mujoco.readthedocs.io/)
[![JAX / Brax PPO](https://img.shields.io/badge/RL-JAX%20%C2%B7%20Brax%20PPO-6366f1?style=flat-square)](https://github.com/jax-ml/jax)
[![RTNeural C++](https://img.shields.io/badge/Deploy-RTNeural%2050Hz%20(720%E2%86%9212)-10b981?style=flat-square)](hardware/)
[![Perception](https://img.shields.io/badge/Perception-100%25%20Blind%20Proprioception-f59e0b?style=flat-square)](dillo_mjx/terrain_detector_3d.py)
[![Stage 4 Benchmark](https://img.shields.io/badge/Stage%204%20Composite%20Tracks-100%25%20(16%2F16)-22c55e?style=flat-square)](scripts/benchmark_stage4_autonomous_switching.py)

<p align="center">
  <img src="docs/media/stage4_composite_switching.gif" width="88%" alt="DILLO Stage 4 Autonomous Bimodal Switching across Slopes and Rough Terrain" />
</p>

*零视觉 / 零激光雷达：仅凭 `20 × 36`（`0.40 s @ 50 Hz`）本体感觉历史，在 14.5 m 六段复合赛道（平地高速滚动 → `+5°` 上坡切行走 → 坡顶切回滚动 → `-5°` 下坡再生制动 → `35 mm` 崎岖乱石二次切行走 → 出乱石区起滚冲线）完成全自主双模态闭环切换。*

[**项目索引**](PROJECT_INDEX.md) · [**工作流与接口指南**](docs/current_workflows_zh.md) · [**地形感知与自主切换路线图**](docs/terrain_mode_switching_roadmap_zh.md) · [**实验注册表**](experiments/registry.csv)

</div>

---

## 核心特性 (Key Highlights)

- **严苛统一的端侧实机接口 (`720 → 12`, `50 Hz`)**：四大底层运动原语全部共享完全一致的 `20 × 36` 因果本体观测滑窗（IMU 角速度、重力投影、速度指令、12 维关节角偏置与上一拍归一化动作）及底层 PD 增益（`kp = 5.0, kd = 0.1`, 扭矩限幅 `±3.0 N·m`），**零外部相位时钟、零后置动作滤波器**，可直接导出至 C++ `RTNeural` 控制器运行。
- **质心稳态滑行全向行走 (`Walk V8`)**：在完整 MJX 接触动力学中引入三维 `SE(2)` 逆运动学锁相环（PLL Cadence Locking, `~2.12 Hz`）与整机质心（CoM）三维线加速度/躯干角加速度阻尼，相比前代步态躯干横滚/俯仰角速度 RMS 降低 **`65.7%–80.0%`**，姿态峰峰值摆幅压缩至 **`1.98° / 1.35°`**，左右转向镜像对称误差 **`< 1%`**。
- **全速域对称转向与下坡制动滚动 (`Roll V7`) + 零偏航起滚 (`Stand-to-Roll V6`)**：`Roll V7` 覆盖 `0.35–1.40 m/s` 连续调速、`±0.50 rad/s` 左右对称外展侧倾转向及 `-6° ~ -10°` 下坡再生制动；`Stand-to-Roll V6` 支持静止与任意步态相位热起滚（静态起滚航向漂移 **`-0.04°`**，8 相位热切换均值 **`4.14°`**，`100%` 捕获率）。
- **纯本体感觉双头离散地形与上下坡估计器 (`Terrain Estimator V4`)**：基于因果接触足迹与地形波长解耦标定训练轻量化 `723 → 256 → 128 → 4` ELU MLP，无需回归精确连续坡角即可同时输出**粗糙/平坦概率**（滚动粗糙度 `ROC-AUC = 0.897`）与**下坡 / 平地 / 上坡离散三分类**（总体准确率 **`96.28%`**，行走态 **`97.39%`**，滚动态 **`95.38%`**，上下坡反向误判 **`0 / 14,475`**）。
- **物理捕获域门控与复合地形 `100%` 自主通行**：结合防抖迟滞、最短驻留、对称驻留起滚（`SETTLE_FOR_ROLL`）、质心非对称起立捕获域（`Roll-to-Stand V1`）及凹谷势能守恒相位推进，在 4 类 14.5 m 复合赛道实现 **`100% (16/16)`** 完赛率与存活率。

---

## 系统架构 (System Architecture)

```mermaid
flowchart LR
    subgraph Obs["50 Hz 纯本体感知滑窗 (无视觉 / 无 LiDAR)"]
        H["20 × 36 历史张量 (720-D)<br/>IMU ω · 重力投影 g · 指令 cmd<br/>12-DoF 关节偏置 · 上一拍动作"]
    end

    subgraph Est["在线双头地形估计器 V4"]
        MLP["723 → 256 → 128 → 4 ELU MLP"]
        H1["Head 1: 粗糙 / 平坦分类<br/>(Rough vs Smooth)"]
        H2["Head 2: 离散坡度三分类<br/>(Downhill / Flat / Uphill, 96.3%)"]
        MLP --> H1
        MLP --> H2
    end

    subgraph FSM["安全迟滞切换状态机"]
        SM["ModeSwitchStateMachine<br/>最短驻留 2.5s · 滞回确认<br/>对称驻留起滚 · 捕获域门控起立<br/>下坡自动降速 0.45 m/s 再生制动"]
    end

    subgraph Prim["四大冻结神经网络原语 (统一 720→12 · kp=5.0, kd=0.1)"]
        W8["Walk V8<br/>PLL 质心稳态对角小跑"]
        S2R["Stand-to-Roll V6<br/>对称零偏航团身起滚"]
        R7["Roll V7<br/>全速域转向与下坡制动滚动"]
        R2S["Roll-to-Stand V1<br/>动量窗/捕获域展开起立"]
    end

    H --> MLP
    H --> Prim
    H1 --> SM
    H2 --> SM
    SM -->|"模式调度 & 速度斜坡"| Prim
```

---

## 双模态运动原语演示 (Locomotion Primitives Showcase)

| `Walk V8` 整机质心稳态滑行 (`V7` vs `V8`) | `Roll V7` 高速对称转向与 `-6°` 下坡制动 | 全链路双模态闭环切换 (`Walk ↔ Roll`) |
|:---:|:---:|:---:|
| <img src="docs/media/walk_v8_com_glide.gif" width="100%" alt="Walk V8 CoM Glide" /> | <img src="docs/media/roll_v7_steer_and_downhill.gif" width="100%" alt="Roll V7 Steering and Downhill Braking" /> | <img src="docs/media/bimodal_transitions_cycle.gif" width="100%" alt="Bimodal Transitions Cycle" /> |
| 躯干 `\|ω_xy\|` 下降 **65.7%–80.0%**，三维质心加速度下降 **28.0%**，触地冲击峰值下降 **22.6%** | 最高 **1.40 m/s** 巡航，**±0.50 rad/s** 左右对称转向，下坡自动再生制动稳速 | `Walk V8 → S2R V6 (Δψ=-0.04°) → Roll V7 → R2S V1 → Walk V8` 零外部时钟无缝衔接 |

---

## 定量评测基准 (`500 Hz mj_step` CPU MuJoCo)

### 1. Stage 4 复合地形全自主切换消融实验（14.5 m × 4 赛道 × 4 随机地形种子 = 48 回合）

| 复合赛道 (`14.5 m`) | 地形组成 | 策略模式 | 完赛率 | 存活率 | 平均耗时 (s) | 平均速度 (m/s) | 单位能耗 (`∫τ²dt/m`) |
|---|---|---|---:|---:|---:|---:|---:|
| **`roll_first`** | 平地 → `38 mm` 乱石带 → 平地 | 纯行走 (`Walk V8`) | 100% | 100% | 34.45 | 0.421 | 4.86 |
| | | **自主双模态切换 (`Auto-Switch`)** | **100%** | **100%** | **23.49** | **0.620 (+47.3%)** | **3.29 (-32.4%)** |
| **`walk_first`** | 双段 `35 mm` 乱石带夹中段平地 | 纯行走 (`Walk V8`) | 100% | 100% | 34.61 | 0.419 | 4.89 |
| | | **自主双模态切换 (`Auto-Switch`)** | **100%** | **100%** | **27.66** | **0.526 (+25.5%)** | **4.03 (-17.6%)** |
| **`slope_test`** | 平地 → `+6°` 上坡 → 坡顶 → `-6°` 下坡 | 纯滚动 (`Roll V7`) | **0% (卡死 3.26 m)** | 100% | 42.00 | 0.078 | 12.29 |
| | | 纯行走 (`Walk V8`) | 100% | 100% | 35.42 | 0.409 | 5.07 |
| | | **自主双模态切换 (`Auto-Switch`)** | **100%** | **100%** | **29.41** | **0.498 (+21.7%)** | **4.05 (-20.2%)** |
| **`composite_slope_rough`** | `±5°` 连续上下坡 + `35 mm` 乱石带 | 纯滚动 (`Roll V7`) | **50% (均距 9.13 m)** | 100% | 30.77 | 0.416 | 6.92 |
| | | 纯行走 (`Walk V8`) | 100% | 100% | 35.05 | 0.414 | 4.98 |
| | | **自主双模态切换 (`Auto-Switch`)** | **100%** | **100%** | **37.05** | **0.392 (全通过)** | **5.20 (-24.9% vs 滚)** |

### 2. 各子系统核心指标汇总

| 模块 | 核心指标 | 实测结果 (`500 Hz mj_step`) |
|---|---|---|
| **`Walk V8`** | 巡航/高速躯干角速度 RMS `\|ω_xy\|` · 姿态峰峰值 · 转向对称性 | `0.363 / 0.249 rad/s`（较 V7 **-65.7% / -80.0%**）· Roll/Pitch `1.98° / 1.35°` · 左右转向 `+0.532 / -0.528 rad/s` |
| **`Stand-to-Roll V6`** | 静态起滚航向漂移 · 行走 8 相位热起滚成功率与平均偏航 | 静态 `Δψ = -0.040°`（`1.02 s` 入轨）· 8 相位 **`100%`** 捕获（均值 `\|Δψ\| = 4.14°`） |
| **`Roll V7`** | 可控速度范围 · 对称转向率 · 下坡再生制动 | `0.35–1.40 m/s` `100%` 存活 · `±0.35 / ±0.50 rad/s` 左右对称无掉速 · `-6°` 下坡稳速 `0.45 m/s` |
| **`Roll-to-Stand V1`** | 动量窗 / 静态捕获域起立成功率与稳定姿态倾角 | `100%` 成功起立（静态捕获域 `pitch ∈ [-58°, +42°]`，稳定后倾角 `< 0.4°`） |
| **`Terrain Estimator V4`** | 离散坡度三分类准确率 · 上下坡反向误判 · 滚动粗糙度 AUC | 总体 **`96.28%`**（行走 `97.39%` / 滚动 `95.38%`）· 上下坡反向误判 **`0 例`** · 滚动粗糙度 `AUC = 0.897` |

---

## 仓库目录结构 (Repository Structure)

| 目录 / 文件 | 职责说明 |
|---|---|
| [`dillo/`](dillo/) | 机器人几何参数、MJCF 模型构建器与平面/三维 CEM 基线控制器 |
| [`dillo_mjx/`](dillo_mjx/) | MJX 并行强化学习环境、奖励函数、领域随机化、三维 `SE(2)` 逆运动学步态参考库（`kinematic_gait_reference.py`）、在线双头地形估计器与切换状态机（`terrain_detector_3d.py`） |
| [`scripts/`](scripts/) | 四大运动原语与地形估计器的训练、数据采集、RTNeural 导出、闭环定量评测及高清视频渲染入口 |
| [`assets/`](assets/) | RollingQuad 2 CAD 网格、URDF 与等误差 9 凸包高速碰撞 MJCF（`rollingquad_abd10_convex.xml`） |
| [`hardware/`](hardware/) | C++ 端侧 50 Hz 交接控制器与实机硬件校验工具 |
| [`tests/`](tests/) | 运动学逆解、对称性等变约束、奖励函数、地形检测器与导出契约回归单元测试 |
| [`docs/`](docs/) | 各主线技术设计文档、路线演进活文档与演示媒体素材 |
| [`experiments/registry.csv`](experiments/registry.csv) | 关键里程碑实验假设、参数变更与验收台账 |

---

## 环境安装与快速复现 (Quickstart)

在仓库根目录下安装依赖：

```bash
# 1. 本地 CPU MuJoCo 闭环评测、地形估计器训练与高清渲染依赖
python -m pip install -r requirements.txt

# 2. 多卡 GPU MJX / Brax PPO 大规模并行训练依赖（Linux + NVIDIA GPU）
python -m pip install -r requirements-mjx.txt

# 3. 独立滚动速度估计器依赖（可选）
python -m pip install -r requirements-estimator.txt
```

### 核心训练、评测与可视化入口

| 任务模块 | 执行命令示例 | 说明 |
|---|---|---|
| **1. 行走策略训练 (`Walk V8`)** | `python -m scripts.train_ppo_deploy_v8 --steps 110000000 --envs 4096 --out results/walk_v8` | PLL 锁相 `SE(2)` IK 引导 + 整机质心/躯干稳态阻尼 PPO |
| **2. 持续滚动训练 (`Roll V7`)** | `python -m scripts.train_mjx_3d_roll_student_dr_ppo <student> --full-spectrum-v7-recipe --out results/roll_v7` | 全速域（`0.35–1.30 m/s`）、对称外展侧倾转向与 `±10°` 坡道 DR-PPO |
| **3. 站立起滚训练 (`Stand-to-Roll V6`)** | `python -m scripts.train_mjx_3d_stand_to_roll --stage full_stand --symmetric-v6-recipe --restore-checkpoint <prev>` | 双向镜像对称 + 航向锁定分阶段课程 PPO |
| **4. 滚动起立训练 (`Roll-to-Stand V1`)** | `python -m scripts.train_mjx_3d_transition_ppo --out results/r2s_v1` | 动态制动、展开与稳定站立 PPO（`export_transition_rtneural` 导出） |
| **5. 本体地形数据采集与 `Estimator V4` 训练** | `python -m scripts.collect_terrain_estimator_data --walk-policy <walk.json> --roll-policy <roll.json> --handoff-bank <bank.npz> --out results/est_data`<br/>`python -m scripts.train_terrain_estimator --dataset results/est_data/dataset.npz --epochs 45 --out results/est_fit` | CPU 并行采集 `20×36` 因果接触序列并训练 `723→256→128→4` 双头离散分类器（支持 JAX 或纯 NumPy AdamW） |
| **6. Stage 4 复合赛道闭环消融基准** | `python -m scripts.benchmark_stage4_autonomous_switching --walk-policy <walk.json> --s2r-policy <s2r.json> --roll-policy <roll.json> --r2s-policy <r2s.json> --handoff-bank <bank.npz> --estimator-json <est.json> --tracks roll_first walk_first slope_test composite_slope_rough --seeds 4 --max-seconds 42 --out results/stage4_eval` | 4 赛道 × 3 策略（纯行走 / 纯滚动 / 自主切换）48 回合定量评测 |
| **7. `Walk V8` 500 Hz 质心振动评测** | `python -m scripts.eval_walk_v8_com_vibration` | 500 Hz 物理步频整机质心加速度、躯干 6-DoF 抖动与触地冲击评测 |
| **8. 高清闭环演示视频渲染** | `python -m scripts.render_v5_v7_showcase_videos --only v2,v3,v4,v5,v6` | 渲染 `1280×720` 30 fps 真实 `mj_step` 双模态切换与复合赛道 HUD 视频 |

> **说明**：根据仓库轻量化管理规范（见 [`.gitignore`](.gitignore)），大规模训练日志、`results/` 评测产物与导出的 `RTNeural` 权重文件默认保留在本地或通过 Release 分发，不直接混入源码树。

### 运行回归单元测试

```bash
python -m unittest tests.test_kinematic_gait_reference tests.test_walk_v5_gait tests.test_walk_v6_symmetry tests.test_walk_v8_com_stability tests.test_stand_to_roll_training tests.test_mjx_3d_reward tests.test_rolling_student_dr_ppo_3d -v
```
