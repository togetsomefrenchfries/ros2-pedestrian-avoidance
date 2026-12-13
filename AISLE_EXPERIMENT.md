# 12 个移动障碍物实验记录

## 怎样复现

在 Ubuntu 终端进入克隆的仓库根目录。启动脚本会检查依赖并在当前目录完成编译。

```bash
bash project.sh baseline --gui
bash project.sh demo --gui
```

两条命令依次跑，各自启动全新的 Gazebo，完成后自动关闭。去掉 `--gui` 即为本次无界面测试。默认种子 7，仿真时间 15.3 秒开始导航，默认 ROS 域 87。每次在 `runs/` 下创建独立目录。实验进程正常退出只代表记录完成，导航成败看 `metrics.json` 的 `outcome`。

## 先看原版为什么撞

原版运行两次都发生接触。复现 4 号碰撞的那次，起步约 37.69 秒后碰撞，最后一次规划日志中里程计估计机器人位于 (4.26, −3.21) 米。按同一时间插值得到的 Gazebo 位置为 (5.10, −1.62) 米，差约 1.80 米。车身已经进入移动障碍物可以到达的区域。原用户日志没有独立位姿，不能把本次复现的实测坐标当成原用户那一轮的真值。

## 逐次试验

所有记录都采用 Predictive DWB 和相同的 aisle 参考路点，线速度范围 0 至 0.22 米/秒。除两次原版外，各项逐行累加。用时从收到导航任务起算，碰撞或终止时间不能当作完成时间。

| 版本 | 结束原因 | 用时（仿真秒） | 日志 |
| --- | --- | ---: | --- |
| 原版 1 | 碰到 6 号，录包中断，独立 CSV 完整 | 58.15 | [指标](docs/examples/aisle-wheel-67ffo07y/metrics.json) |
| 原版 2 | 碰到 4 号 | 37.69 | [指标](docs/examples/aisle-wheel-kzzk9s3r/metrics.json) |
| 加 IMU | 掉头往回开，超时 | 170.00 | [指标](docs/examples/aisle-imu-t_dks41f/metrics.json) |
| 再加 GoalAlign | 碰到低矮箱子 | 59.84 | [指标](docs/examples/aisle-imu-align-2n_a24sn/metrics.json) |
| 再过滤墙面 | 碰到低矮箱子 | 59.09 | [指标](docs/examples/aisle-imu-align-walls-ae40dc8g/metrics.json) |
| 再检查已知箱体 | 箱子前停滞，Nav2 判定无进展 | 94.77 | [指标](docs/examples/aisle-imu-align-walls-map-674gcf4s/metrics.json) |
| 仅缩短前向裁剪 | 路径被裁空，配置失败 | 4.57 | [指标](docs/examples/aisle-imu-align-walls-map-local-0r7emy0t/metrics.json) |
| 同时调整裁剪距离为 0.65 和 0.85 米 | 到达，无接触记录 | 105.13 | [指标](docs/examples/aisle-imu-align-walls-map-local-k64ltit3/metrics.json) |

最后一轮，实际终点离目标约 0.169 米，满足 0.18 米容差。机器人中心到低矮箱体边缘的最近采样距离为 0.314 米。里程计速度低于 0.02 米/秒的时间合计 11.1 秒，包含转向和起停。原版 2 与最终版的录包均通过 SQLite 完整性检查。

![灰虚线为原版估计，红线为原版实际，绿线为最终版实际，浅灰线为障碍物移动范围](docs/examples/aisle-imu-align-walls-map-local-k64ltit3/comparison.png)

## 对照代码看算法

原版 2 和最后一轮都取起步后前 37.6 秒，按每个规划记录时刻对齐 Gazebo 位姿。两次的位置均方根误差分别为 1.149 米和 0.013 米，平均绝对航向误差分别为 19.35° 和 0.12°。同一时刻新版的位置是 (5.36, −3.03) 米。此处的误差包含消息延迟，反映仿真中的表现。

同样统计到仿真时间 52.9 秒，只计有当帧观测、预测步长为零、被标为移动、与南墙相距不足 7 厘米的记录。加 GoalAlign 后有 142 条，再加墙面过滤后为 0 条。一个目标可以被连续记录多次，两组都在后续碰到了箱子。

1. [航向修正](dynamic_avoidance/heading_odom.py) 将 IMU 与轮式里程计按时间配对。[位移计算](dynamic_avoidance/wheel_travel.py) 取轮子测得的有符号路程，沿 IMU 给出的车头方向累加。导航和激光跟踪使用相同的坐标变换。Gazebo 位姿只用于事后核对。仿真 IMU 提供绝对姿态，实车效果需要重新验证。
2. [实验启动器](evaluation/aisle.py) 复制 DWB 配置后加入 Nav2 自带的 GoalAlign，惩罚偏离局部目标的朝向。车子仍然不能直接倒车，但可以转身后往回开。局部路径裁剪参数决定 DWB 能看到哪一段参考路，行人预测仍为两秒。
3. [墙面过滤](dynamic_avoidance/tracking.py) 仅当整簇点都贴近同一已知墙面时才从动态跟踪中去除，原始激光仍送给代价地图。这个启发式可能漏掉紧贴墙面的物体。
4. [预测评分](nav2/crowd_dwb/src/predictive_critic.cpp) 对每条候选轨迹采样，用[旋转矩形距离](nav2/crowd_dwb/src/prediction.hpp)检查已知静态箱体。扣除机器人半径后，间距不足 16 厘米开始加代价，低于 4 厘米则拒绝前进。静态地图和仿真场景尺寸用单元测试核对。

## 怎样解读

固定种子和启动时间仍可能出现不同结果。每种修改只跑一次，不能估算碰撞率，也不能据此判断协方差预测有没有改善等待时间。建议把定位、局部规划和地图配置在各组固定下来，再对比 reactive、fixed、predictive，使用多个种子和启动时刻。把到达率、碰撞率、低速时长和真实最近行人间距分开统计。当前最近激光回波也可能来自墙或箱子。
