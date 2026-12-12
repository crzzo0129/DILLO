# DILLO 项目索引

更新日期：2026-12-12。

## 主线文档

| 主线 | 文档入口 |
|---|---|
| 当前代码入口、模型与部署契约 | [current_workflows_zh.md](docs/current_workflows_zh.md) |
| 本体感知地形识别与双模态自主切换路线图 | [terrain_mode_switching_roadmap_zh.md](docs/terrain_mode_switching_roadmap_zh.md) |
| 三维行走基线（CEM 参考） | [walk_cem_zh.md](docs/walk_cem_zh.md) |
| 持续滚动（实机观测蒸馏） | [3d_roll_real_observation_distillation_zh.md](docs/3d_roll_real_observation_distillation_zh.md) |
| 持续滚动（全速域命令 DR-PPO） | [rolling_student_command_ppo.md](docs/rolling_student_command_ppo.md) |
| Stand→Roll 分阶段与对称起滚 | [stand_to_roll_training_pipeline_summary_zh.md](docs/stand_to_roll_training_pipeline_summary_zh.md) |
| Roll→Stand 俯仰动量窗热切换 | [roll_to_stand_pitch_hot_switch.md](docs/roll_to_stand_pitch_hot_switch.md) |
| 独立滚动速度估计器 | [rolling_velocity_estimator_zh.md](docs/rolling_velocity_estimator_zh.md)、[rolling_velocity_estimator_calibrated_zh.md](docs/rolling_velocity_estimator_calibrated_zh.md) |

## 核心脚本分类

- **强化学习与监督训练入口**：
  - 行走主线：`train_ppo_deploy_v8`（最新 PLL 锁相 `SE(2)` IK + 质心稳态阻尼）、`train_ppo_deploy_v7`、`train_ppo_deploy_v6`、`train_ppo_deploy_v5`、`train_ppo_deploy_v4`
  - 持续滚动主线：`train_mjx_3d_roll_distillation`、`train_mjx_3d_roll_student_dr_ppo`（支持 `--full-spectrum-v7-recipe`）、`run_rolling_speed_fast`
  - 双模态过渡主线：`train_mjx_3d_stand_to_roll`（支持 `--symmetric-v6-recipe`）、`distill_stand_to_roll_symmetry`、`train_mjx_3d_transition_ppo`
  - 感知与速度估计器：`train_terrain_estimator`（双头粗糙度 + 三分类上下坡估计器，支持 JAX 或纯 NumPy AdamW）、`train_rolling_velocity_estimator`
- **标定与数据采集**：`collect_terrain_estimator_data`、`collect_rolling_handoff_bank`、`calibrate_cem_steering`、`collect_calibrated_rolling_velocity_data`、`collect_rolling_velocity_data`、`collect_cem_cycle_data`、`collect_cem_startup_data`、`collect_reference_roll_to_stand`
- **导出与实机部署准备**：`export_rtneural`、`export_stand_to_roll_student`、`export_transition_rtneural`、`prepare_rolling_hardware_export`
- **模型构建与碰撞几何**：`build_primitive_collision`、`build_simple_convex_collision`、`bake_abduction`、`bake_terrain`
- **闭环基准评测与高清可视化**：
  - Stage 1/3/4 复合地形与自主切换基准：`benchmark_terrain_boundary`、`benchmark_stage3a_detector`、`benchmark_stage4_autonomous_switching`
  - 原语专项定量评测：`eval_walk_v8_com_vibration`、`evaluate_systematic_v5_v7_suite`、`eval_walk_v6_vs_v5`、`evaluate_rolling_velocity_estimator`、`simulate_rolling_policy_sequence`、`rolling_handoff`
  - 高清物理渲染：`render_v5_v7_showcase_videos`、`render_walk_v8_showcase_videos`、`render_walk_v7_showcase_videos`、`render_ik_gait_reference_previews`、`render_mjx_3d_policy`、`render_rolling_student_json`
