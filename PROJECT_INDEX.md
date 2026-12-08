# DILLO 项目索引

更新日期：2026-12-08。

## 主线文档

| 主线 | 文档入口 |
|---|---|
| 当前代码入口、模型与接口 | [current_workflows_zh.md](docs/current_workflows_zh.md) |
| 三维行走基线 | [walk_cem_zh.md](docs/walk_cem_zh.md) |
| 持续滚动（实机观测蒸馏） | [3d_roll_real_observation_distillation_zh.md](docs/3d_roll_real_observation_distillation_zh.md) |
| 持续滚动（命令 PPO） | [rolling_student_command_ppo.md](docs/rolling_student_command_ppo.md) |
| Stand→Roll | [stand_to_roll_training_pipeline_summary_zh.md](docs/stand_to_roll_training_pipeline_summary_zh.md) |
| Roll→Stand 热切换 | [roll_to_stand_pitch_hot_switch.md](docs/roll_to_stand_pitch_hot_switch.md) |
| 独立速度估计器 | [rolling_velocity_estimator_zh.md](docs/rolling_velocity_estimator_zh.md)、[rolling_velocity_estimator_calibrated_zh.md](docs/rolling_velocity_estimator_calibrated_zh.md) |

## 核心脚本分类

- **训练/启动（8）**：`train_ppo_deploy_v4`、`train_mjx_3d_roll_distillation`、`train_mjx_3d_roll_student_dr_ppo`、`run_rolling_speed_fast`、`train_mjx_3d_stand_to_roll`、`distill_stand_to_roll_symmetry`、`train_mjx_3d_transition_ppo`、`train_rolling_velocity_estimator`
- **标定与数据采集（7）**：`calibrate_cem_steering`、`collect_calibrated_rolling_velocity_data`、`collect_rolling_velocity_data`、`collect_cem_cycle_data`、`collect_cem_startup_data`、`collect_reference_roll_to_stand`、`collect_rolling_handoff_bank`
- **导出与部署准备（4）**：`export_rtneural`、`export_stand_to_roll_student`、`export_transition_rtneural`、`prepare_rolling_hardware_export`
- **模型构建（4）**：`build_primitive_collision`、`build_simple_convex_collision`、`bake_abduction`、`bake_terrain`
- **评估、回放与可视化（17）**：`evaluate_3d_symmetric_cem_reference`、`evaluate_rolling_velocity_estimator`、`inspect_transition_roll_snapshots`、`rolling_handoff`、`run_handcrafted_roll_to_stand`、`simulate_rolling_policy_sequence`、`prepend_roll_to_stand_replay`、`render_mjx_3d_policy`、`render_rolling_student_json`、`analyze_rolling_student_5s`、`render_stand_to_roll_checkpoint`、`visualize_rolling_student`、`view_3d_cem_reference`、`walk_cem`、`mjx_3d_smoke`、`mjx_3d_transition_smoke`、`collect_rolling_ppo_diagnostics`
