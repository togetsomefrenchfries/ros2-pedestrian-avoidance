# 轮式里程计与 IMU 航向融合实验

这里估计的是机器人自身的二维位姿。行人跟踪继续使用原来的线性 KF，DWB 的行人预测时长和评分规则保持不变。

## 本次实测

两组使用 seed 7 和 15.3 秒起步，地图和控制器 YAML 的 SHA-256 分别一致。每组只跑了一次，控制回调时序和实际行驶轨迹会有差异。

| 在线指标 | [直接修正](runs/aisle-imu-align-walls-map-local-8iahy8zt/metrics.json) | [EKF](runs/aisle-ekf-align-walls-map-local-ffq1yn3_/metrics.json) |
| --- | ---: | ---: |
| Nav2 结果 | goal | goal |
| 接触通知 | 0 | 0 |
| 用时 / 秒 | 105.945 | 105.773 |
| 低速 / 秒 | 11.8 | 11.6 |
| 规划器采样位置 RMSE / 厘米 | 1.372 | 0.575 |
| 规划器采样平均绝对航向误差 / 度 | 0.093 | 0.107 |
| 停稳后的真实目标距离 / 厘米 | 17.73 | 18.49 |

停稳距离来自各自 `truth.csv` 的最后一帧，到 (15, 0) 的欧氏距离。它不同于 `metrics.json` 中最后一条规划样本时刻的距离。Nav2 判断依据估计位姿，若按真实停车距离不超过 18 厘米验收，只有直接修正这次达标。

![在线定位误差与同输入回放](runs/ekf-replay-yr8nbjbc/comparison.png)

[配对回放原始数据](runs/ekf-replay-yr8nbjbc/paired.csv) 中，原始成功录包的位置 RMSE 为 0.813 和 0.815 厘米，4 号碰撞复现录包为 0.885 和 0.886 厘米。两种方法的定位误差相近。额外加入 1° 或 3° 噪声后，两个录包的每个噪声种子中 EKF 的航向 RMSE 都更低，但平均位置 RMSE 没有下降。此处的噪声仅在离线回放中注入，已知其方差。在线单次结果不足以说明 EKF 能稳定提高定位精度或缩短通行时间。

## 运行

在构建过 Nav2 插件的 Ubuntu 工作区中依次运行。需要观察 Gazebo 时，在命令末尾加 `--gui`。

```bash
cd "$HOME/ros2_ws/Final Project"
bash run_aisle.sh --corrected --align --filter-walls --map-boxes --local-goal --seed 7 --start 15.3
bash run_aisle.sh --ekf --align --filter-walls --map-boxes --local-goal --seed 7 --start 15.3
```

两种模式互斥。省略这两个选项时保留原始轮式里程计，依赖校正的地图选项需同时关闭。运行目录下的 `metrics.json` 记录到达状态、定位误差和低速时长。低速包括起步、转向和停车，不能直接等同于等待行人。

## 对应课件

- 第 8 讲第 10、14–16 页的里程计和协方差传播。两种估计器都使用相邻轮式位姿之差沿中间航向的投影，得到有符号位移。直接版使用前后 IMU 航向的中间角积分。
- 第 5 讲和第 10 讲第 2–5 页的非线性预测与观测校正。[pose_ekf.py](dynamic_avoidance/pose_ekf.py) 里的状态为 `[x,y,theta]`，控制输入为轮式增量 `[ds,dtheta]`。用中点近似，方向取 `theta + dtheta/2`，位置增加 `ds [cos, sin]`，航向增加 `dtheta`。用模型对状态和输入的雅可比矩阵传播协方差。
- IMU 提供 yaw 观测，`H = [0,0,1]`。角度残差按最短角度计算，Joseph 形式更新协方差。由于存在状态间的交叉协方差，航向观测也能影响位置更新。长时间平移漂移仍需外部位置观测约束。这里没有用墙面、地标或 Gazebo 真值更新 EKF。
- [heading_odom.py](dynamic_avoidance/heading_odom.py) 在时间戳差小于 12 ms 时配对。EKF 把后验协方差写入 `/odom` 中 x、y、yaw 对应的行列，发布一致的 TF，速度沿用轮式测量。DWB 没有把这份新增的机器人协方差加入避障间距。

初始位置设在已知原点，首个航向来自 IMU。增量方差取 `Qss=(0.02 ds)^2 + 0.0005^2 dt`、`Qaa=(0.25 dtheta)^2 + (0.01 ds)^2 + 0.003^2 dt`，单位使用米、秒、弧度。转向时留出更大的轮式角度误差。IMU 有有效航向方差时使用该值，未知时假设标准差为 0.1°。这些是实验假设，未经传感器标定。

## 同输入配对回放

使用已关闭且含 `truth.csv` 的实验目录。示例输入分别是此前的成功记录和复现 4 号碰撞的原版轮式记录。

```bash
source /opt/ros/jazzy/setup.bash
source nav2/install/local_setup.bash
python3 -m evaluation.compare_pose runs/aisle-imu-align-walls-map-local-d4g4853o runs/aisle-wheel-kzzk9s3r
```

[compare_pose.py](evaluation/compare_pose.py) 在两个估计器间共享时间戳完全一致的轮式与 IMU 样本。对同一包分别回放原始航向、叠加 1° 和 3° 标准差的独立高斯白噪声。每个非零档使用随机种子 0 至 9。两种方法收到完全相同的带噪航向，EKF 的观测方差加上已知注入方差。输出 `runs/ekf-replay-*/paired.csv`，表内每行是单次回放的 RMSE。

在线误差按规划器日志时刻对齐，包含消息延迟。回放误差按传感器时间戳对齐。真值只参与评估。回放不改变车的实际走法，不能从中推断换用估计器后的碰撞率或通行时间。

## 真实传感器下的航向模型对比

`--sensors realistic` 时，IMU yaw 是有零偏和刻度误差的陀螺积分值（见 [imu_device.py](simulation/imu_device.py)）。原 EKF 仍按 σ 0.1°、各次独立处理这个观测，seed 7 那次协方差严重过度自信。`--ekf-model` 增加两种航向模型：

- `growing`：观测方差 `R = 0.1°² + (0.03°/s · t)² + (1% · 累计转角)²`，仍把 IMU yaw 当作绝对观测。
- `gyro`：状态 `[x, y, θ, b, k]`，用 IMU yaw 的增量预测航向，真实转角为 `Δψ(1-k) - b·dt`。零偏 `b` 按 τ = 300 s 的随机游走传播，刻度误差 `k` 先验 σ 为 1%。没有航向观测，不确定度只增不减。轮式转角会打滑，所以不参与航向。

这两种都只是让协方差与误差相符，不能消除漂移，因为仍然没有绝对位置或航向观测。

```bash
bash runs/heading-models/run_all.sh
```

脚本依次在线跑 `growing` 和 `gyro` 两次，然后用 [compare_heading_models.py](evaluation/compare_heading_models.py) 离线配对回放：每次运行取 bag 里的 `/imu/sim` 和 `/wheel/odom`，用 20 个 IMU 误差种子重新生成陀螺误差，让各估计器使用完全相同的输入。输出 `offline/heading_models.png`、`paired.csv`、`summary.json`，以及五次在线运行的 `report/`。离线回放沿用在线时走过的路径，只比较估计，不比较闭环导航。
