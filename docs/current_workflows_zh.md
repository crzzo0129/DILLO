# 当前入口、模型与接口

在仓库根目录 `DILLO/` 下使用 `python -m scripts.<module>` 执行命令。

## 包结构说明

- `dillo/`：机器人几何参数、MJCF 模型生成器与平面/三维 CEM 参考基线。
- `dillo_mjx/`：
  - MJX 任务环境、奖励函数、领域随机化与 Wrapper；
  - 三维全向对角小跑 `SE(2)` 逆运动学参考与因果锁相匹配库（`kinematic_gait_reference.py`）；
  - 行走部署训练核心库（`walking_ppo_core`、`walking_deploy_env`、`walking_deploy_v2`、`deployment_walking_v2`、`deploy_terrain`）；
  - 在线本体感觉地形检测器、双头离散地形/上下坡估计器与安全迟滞切换状态机（`terrain_detector_3d.py`）。

## 统一实机部署控制契约 (`720 → 12`, `50 Hz`)

四大运动原语（行走、站立起滚、持续滚动、滚动起立）共享统一的 `50 Hz` C++ `RTNeural` 接口：
- **输入 (`720` 维)**：最新拍在前的 `20 × 36` 本体观测滑窗（每拍含 `3` 维机体角速度、`3` 维重力投影、`3` 维速度指令 `[vx, vy, wz]`、`3` 维姿态参考 `[0, 0, 1]`、`12` 维关节偏置 `q - center`、`12` 维上一拍有效归一化动作）；
- **输出 (`12` 维)**：`[-1, 1]` 归一化关节位置残差，映射为 `target = clip(center + action * scale, low, high)`，底层伺服增益固定为 `kp = 5.0, kd = 0.1`（扭矩上限 `±3.0 N·m`），无外部相位时钟或后置动作滤波器。

## 各主线最新入口

1. **三维全向行走 (`Walk V8`)**：
   - 训练：`python -m scripts.train_ppo_deploy_v8`（PLL 步频锁定 `SE(2)` IK 参考引导 + 整机质心三维线加速度/躯干角加速度与软着陆阻尼 + 双向左右镜像等变损失）；
   - 500 Hz 质心与躯干抖动评测：`python -m scripts.eval_walk_v8_com_vibration`；
   - 导出：`python -m scripts.export_rtneural`。
2. **持续滚动 (`Roll V7`)**：
   - 蒸馏预训练：`python -m scripts.train_mjx_3d_roll_distillation`；
   - 全速域对称转向与坡道 DR-PPO：`python -m scripts.train_mjx_3d_roll_student_dr_ppo <student> --full-spectrum-v7-recipe`（覆盖 `0.35–1.30 m/s`、`±0.50 rad/s` 外展侧倾转向、`±10°` 上下坡与下坡再生制动）；
   - 导出打包：`python -m scripts.prepare_rolling_hardware_export`。
3. **站立起滚 (`Stand-to-Roll V6`)**：
   - 分阶段对称起滚 PPO：`python -m scripts.train_mjx_3d_stand_to_roll --stage full_stand --symmetric-v6-recipe --restore-checkpoint <prev>`（支持静止与行走 8 相位热切换，零偏航入轨）；
   - 导出：`python -m scripts.export_stand_to_roll_student`。
4. **滚动起立 (`Roll-to-Stand V1`)**：
   - 训练：`python -m scripts.collect_reference_roll_to_stand` + `python -m scripts.train_mjx_3d_transition_ppo`；
   - 导出：`python -m scripts.export_transition_rtneural`（支持俯仰动量窗与非对称静态捕获域 `[-58°, +42°]` 热切换）。
5. **本体感觉双头地形与上下坡估计器 (`Terrain Estimator V4`) + Stage 4 自主双模态切换**：
   - 数据采集：`python -m scripts.collect_terrain_estimator_data`（因果接触足迹坡度与局部去趋势粗糙度双尺度标定）；
   - 双头分类器训练：`python -m scripts.train_terrain_estimator`（`723 → 256 → 128 → 4` ELU MLP，输出粗糙度二分类 + `downhill / flat / uphill` 离散三分类 JSON）；
   - 复合地形闭环消融评测：`python -m scripts.benchmark_stage4_autonomous_switching`；
   - 高清物理演示视频渲染：`python -m scripts.render_v5_v7_showcase_videos` 与 `python -m scripts.render_walk_v8_showcase_videos`。
6. **独立滚动速度估计器**：
   - `scripts.collect_calibrated_rolling_velocity_data` → `scripts.train_rolling_velocity_estimator` → `scripts.evaluate_rolling_velocity_estimator`。
