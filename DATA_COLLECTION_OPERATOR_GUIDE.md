# 数据采集操作说明

本文档面向实际执行数据采集的操作人员，覆盖环境检查、数据采集和数据筛查三个部分。

## 1. 采集前环境检查

### 1.1 基本准备

开始采集前，先确认以下条件：

- 机器人、主臂、相机、ATI 力传感器已经正常上电
- 采集电脑已经连接好所有设备
- 桌面场景已经按任务要求摆放完成
- 采集灯已经打开，保证整段采集过程光照稳定

### 1.2 检查 RealSense 相机

在采集电脑上逐个检查相机：

```bash
realsense-viewer
```

检查要求：

- 所有需要使用的相机都能被识别
- 每个相机画面正常，无黑屏、卡顿、掉线
- 桌面工作区域在画面中心附近
- 关键操作区域不要贴近画面边缘
- 相机曝光正常，没有明显过曝或过暗
- 画面中不要有大面积遮挡

如果发现桌面不在中心、视角偏斜或画面不清晰，请联系负责人。

### 1.3 检查运行环境

正式采集前，需要保证机器人控制和数据采集环境都已准备好。

机器人侧通常需要先启动：（新开三个终端）

```bash
pixi run run-franka-server
pixi run run-gripper-server
pixi run real
```
![主臂形态](finished_assembly.png)

数据采集侧使用 `data_collection_final`。新开终端后先激活环境再进入采集目录后运行：

```bash
source .venv/bin/activate
cd /home/hanyu/Code/factr_ws/data_collection_final
```


## 2. 使用 data_collection_final 采集数据

### 2.1 修改保存目录

不同任务采集前，先修改配置文件中的输出目录：

[example.yaml](/home/hanyu/Code/factr_ws/data_collection_final/configs/example.yaml)

重点检查这一段：

```yaml
output:
  directory: "../runs"
  prefix: "episode"
```

建议按任务分别设置不同文件夹，例如：

```yaml
output:
  directory: "../runs/pick_cube"
  prefix: "episode"
```

或者：

```yaml
output:
  directory: "/home/hanyu/Code/factr_ws/datasets/pick_cube/session_01"
  prefix: "episode"
```

这样可以避免不同任务的数据混在一起。

### 2.2 启动采集程序

```bash
python -m data_collection_final.main --config configs/example.yaml
```

如果你已经把 `collect-final-data` 安装到了当前环境，也可以直接运行：

```bash
collect-final-data --config configs/example.yaml
```

程序启动后会显示当前输出目录和按键说明。

### 2.3 采集按键流程

当前按键逻辑如下：

- 按 `r`：开始录制一条 episode
- 按空格：结束当前 episode
- 结束后按 `y`：保留并保存这一条数据
- 结束后按 `n`：丢弃这一条数据
- 按 `q`：退出采集程序

文件名会自动带编号和具体时间，例如：

```text
episode_0003_20260322_153045.h5
```

### 2.4 单条数据的推荐操作流程

每条 episode 建议按下面流程执行：

1. 确认当前任务物体、桌面场景、灯光和相机画面都正确。
2. 确认夹爪处于打开状态。
3. 将主臂遥操作到初始位姿附近。
4. 按 `r` 开始录制。
5. 完成一次完整操作。
6. 按空格结束录制。
7. 观察本条操作是否有效，再按 `y` 保留或按 `n` 丢弃。
8. 在开始下一条数据前，再次将主臂遥操作到初始位姿附近，并确认夹爪打开。

### 2.5 采集时必须注意的细节

- 每采完一条数据，不要直接开始下一条
- 必须先把主臂回到任务初始位姿附近
- 必须先把夹爪打开，再开始下一条
- 如果执行过程中出现明显失误、遮挡、掉物、碰撞或画面异常，建议结束后按 `n` 丢弃
- 如果中途想退出程序，按 `q`

### 2.6 建议保留的数据质量

建议保留的 episode 应满足：

- 操作过程完整
- 起始状态正确
- 相机画面清晰稳定
- 物体没有长时间被手臂完全遮挡
- 力传感器和机器人动作没有明显异常
- 轨迹符合任务意图

建议丢弃的 episode 常见情况：

- 起始姿态不对
- 夹爪没有打开就开始下一条
- 相机画面偏了、黑屏、严重模糊
- 动作明显失败
- 中途碰撞或人为打断
- 机器人或传感器状态异常

## 3. 使用 data_selection 筛查数据

采集完成后，使用 `data_selection` 对 `.h5` 数据做可视化筛查。

进入目录：

```bash
cd /home/hanyu/Code/factr_ws/data_selection
```

运行可视化脚本：

```bash
python rerun_hdf5.py \
  --data-dir /path/to/h5_dir \
  --pattern "*.h5"
```

例如：

```bash
python rerun_hdf5.py \
  --data-dir /home/hanyu/Code/factr_ws/data_collection_final/runs/pick_cube \
  --pattern "*.h5"
```

### 3.1 当前会重点显示的内容

`teleop` 部分主要查看：

- `ee_pose`
- `gripper_action`
- `timestamp_us`
- `q_cmd`
- `q_follower`
- `q_cmd - q_follower`

另外还会显示：

- 多路相机画面
- ATI 力传感器数据

### 3.2 筛查时建议重点看什么

- 画面是否正常，目标区域是否一直可见
- `q_cmd` 和 `q_follower` 是否总体一致
- `q_cmd - q_follower` 是否长期过大
- `ee_pose` 是否连续，没有明显跳变
- `gripper_action` 是否符合任务过程
- ATI 曲线是否存在明显异常尖峰或长时间失真

### 3.3 筛查后的处理建议

- 明显无效的数据单独移走或删除
- 高质量数据保留在正式数据集目录
- 最好按任务、日期、批次整理文件夹，便于后续训练和回溯

## 4. 推荐的完整工作流

建议实际采集时始终按下面顺序执行：

1. 打开采集灯
2. 用 `realsense-viewer` 检查所有相机
3. 确认桌面在各相机画面中心附近
4. 启动 `franka_server` `gripper_server` 和 `pixi run real`
5. 修改 `data_collection_final` 的保存目录
6. 启动 `data_collection_final` 开始采集
7. 每条数据结束后，先让主臂回到初始位姿附近，并打开夹爪
8. 使用 `data_selection` 做可视化筛查
9. 整理有效数据，归档到对应任务文件夹
