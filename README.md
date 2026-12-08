# DILLO

DILLO 研究 RollingQuad 2 的三维行走、持续滚动、Stand→Roll、Roll→Stand 与独立滚动速度估计。

仓库结构已重构为 `dillo`（核心模型/几何/CEM 基线）、`dillo_mjx`（MJX 环境/奖励/DR/网络与共用部署库）和 `scripts`（各主线最新训练、采集、评估与导出入口）。

详见 [项目索引](PROJECT_INDEX.md) 与 [当前工作流与入口](docs/current_workflows_zh.md)。

## 目录结构

| 目录 | 职责 |
|---|---|
| `dillo/` | 机器人参数、几何、MJCF 模型构建与行走 CEM |
| `dillo_mjx/` | MJX 环境、奖励、随机化、蒸馏/PPO 共用库、切换与速度估计器 |
| `scripts/` | 各主线最新训练入口、数据采集、导出、建模与评估可视化脚本 |
| `assets/` | CAD mesh、URDF、MJCF 与本地控制器标定表（`assets/controllers/`） |
| `deploy_exports/` | 实机部署导出产物 |
| `hardware/` | 实机接管与校验工具 |
| `tests/` | 接口、奖励、导出与回归单元测试 |
| `docs/` | 当前主线使用与部署说明文档 |

## 运行环境

在本目录（`DILLO/`）下执行命令：

```bash
# CPU MuJoCo 依赖
python -m pip install -r requirements.txt

# GPU MJX/PPO 训练依赖（Linux NVIDIA 环境）
python -m pip install -r requirements-mjx.txt

# 独立速度估计器依赖
python -m pip install -r requirements-estimator.txt
```

## 最新训练入口

| 主线 | 最新入口 | 说明 |
|---|---|---|
| 三维行走 | `python -m scripts.train_ppo_deploy_v4` | V4 部署接口直行/低速/DR 行走策略；共用环境与损失逻辑位于 `dillo_mjx/walking_*` |
| 持续滚动（蒸馏） | `python -m scripts.train_mjx_3d_roll_distillation` | CEM 教师 → BC/DAgger 36×20 实机观测蒸馏 |
| 持续滚动（DR PPO） | `python -m scripts.train_mjx_3d_roll_student_dr_ppo` | 基于蒸馏 Student 的 deploy-DR PPO 微调 |
| 持续滚动（多阶段续训） | `python -m scripts.run_rolling_speed_fast` | 速度跟踪与自适应停训续训启动器（共用工具位于 `dillo_mjx/rolling_launcher_utils.py`） |
| Stand→Roll | `python -m scripts.train_mjx_3d_stand_to_roll` | 静止起身到滚动 PPO 训练 |
| Stand→Roll（对称蒸馏） | `python -m scripts.distill_stand_to_roll_symmetry` | 从左/右平均 PPO 教师蒸馏对称 Student |
| Roll→Stand | `python -m scripts.train_mjx_3d_transition_ppo` | 动态制动 + 展开 + 稳定站立 PPO |
| 独立速度估计 | `python -m scripts.train_rolling_velocity_estimator` | 50 Hz 实机观测滚动速度与转向率估计器 |
