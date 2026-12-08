# 当前入口、模型与接口

在仓库根目录 `DILLO/` 下使用 `python -m scripts.<module>` 执行命令。

## 包结构说明
- `dillo/`：机器人参数、三维几何、模型生成器与 CEM 行走参考。
- `dillo_mjx/`：全部 MJX 任务环境、奖励、领域随机化、Wrapper、Walking 部署训练库（`walking_ppo_core`、`walking_deploy_env`、`walking_deploy_v2`、`deploy_*`）、PPO 网络工厂（`ppo_networks`）与滚动启动工具（`rolling_launcher_utils`）。

## 各策略主线

1. **三维行走**：`scripts.train_ppo_deploy_v4`（36×20 实机观测历史、12 维关节残差、支持斜坡/地形、足端球体与对称损失）；导出使用 `scripts.export_rtneural`。
2. **持续滚动**：
   - `scripts.train_mjx_3d_roll_distillation`：CEM 教师 → BC/DAgger 蒸馏 Student；
   - `scripts.train_mjx_3d_roll_student_dr_ppo`：基于蒸馏 Student 的 deploy-DR PPO 微调；
   - `scripts.run_rolling_speed_fast`：速度跟踪续训启动器；
   - 导出与打包使用 `scripts.prepare_rolling_hardware_export`。
3. **Stand→Roll**：
   - `scripts.train_mjx_3d_stand_to_roll`：分阶段 PPO 训练；
   - `scripts.distill_stand_to_roll_symmetry` 与 `scripts.export_stand_to_roll_student`：左右对称教师蒸馏与 RTNeural 导出。
4. **Roll→Stand**：
   - `scripts.collect_reference_roll_to_stand` + `scripts.train_mjx_3d_transition_ppo`；
   - 导出使用 `scripts.export_transition_rtneural`（默认 `batchnorm`）。
5. **独立速度估计器**：
   - `scripts.collect_calibrated_rolling_velocity_data` → `scripts.train_rolling_velocity_estimator` → `scripts.evaluate_rolling_velocity_estimator`。
