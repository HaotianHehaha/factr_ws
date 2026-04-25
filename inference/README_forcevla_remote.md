# ForceVLA 远端推理说明

这份文档说明当前 `wipe_board` 的 ForceVLA 远端推理链路是怎么工作的，以及如果你之后要自己切换 checkpoint、修改输入 schema、排查连通性，应该改哪些文件、按什么顺序检查。

## 当前入口

本地运行入口：

```bash
python /home/hanyu/Code/factr_ws/inference/run_forcevla_wipe_board_inference.py \
  -c /home/hanyu/Code/factr_ws/inference/config_remote_forcevla_wipe_board.yaml
```

主配置文件：

`/home/hanyu/Code/factr_ws/inference/config_remote_forcevla_wipe_board.yaml`

## 当前这条链路到底做了什么

### 本机负责

本机脚本负责：

- 读取机器人状态
- 读取相机
- 读取力传感器历史
- 组装 ForceVLA observation payload
- 通过 websocket 把 payload 发出去
- 接收远端返回的 action chunk
- 本地做 IK
- 本地把关节命令发给机器人

### `a100-062` 负责

`a100-062` 上负责：

- 启动 ForceVLA websocket 推理服务
- 从 `remote_server.checkpoint_dir` 加载 checkpoint
- 对本机发来的 observation 做推理
- 返回 `actions`

## 数据怎么从本机传到 062

当前链路不是把模型从本机传到 062，而是：

1. 本机采 observation
2. 本机连 `ws://127.0.0.1:18000`
3. 本地 `18000` 通过 SSH tunnel 转发到 `a100-062:127.0.0.1:8000`
4. 远端 `8000` 上的 ForceVLA server 做推理
5. 远端把 `actions` 沿同一条 websocket 返回

所以：

- checkpoint 必须事先存在于 `a100-062`
- 本机传的是 observation，不是权重

## 当前配置的自动行为

现在配置里已经开了：

- `remote_server.auto_start: true`
- `ssh_tunnel.enable: true`

这意味着本地 runner 启动时会自动做两件事：

1. 在 `a100-062` 上启动或复用 ForceVLA server
2. 在本机启动或复用 `18000 -> a100-062:8000` 的 SSH tunnel

正常情况下，你不需要手动先起远端服务，也不需要手动再敲一遍 `ssh -L ...`。

## 当前正在使用的 checkpoint

当前配置已经切到：

- `policy_config`: `forcevla_wipe_board_joint_3view_lora_traverse`
- `checkpoint_dir`: `/data/ForceVLA/checkpoints/forcevla_wipe_board_joint_3view_lora_traverse/wipe_board_joint_3view_lora_traverse_20260420_1955/49999`

这套 checkpoint 已经做过 dummy infer 验证，返回：

- `actions` shape 为 `(50, 7)`

## 这套 joint_3view checkpoint 和旧 checkpoint 的关键区别

这次这套 `joint_3view` checkpoint 不是旧的“EE pose + 两路真实图像”输入，而是：

- 需要 `observation.state.q`
- 需要三路图像，其中第三路是 `side_2`
- 输出动作仍然是 `7` 维：`xyz + rpy + gripper`

也就是说，它和旧版 `wipe_board_lora_traverse` 的差异主要在输入 schema，不在输出动作格式。

## 你自己换 checkpoint 时，优先改哪里

如果你想切别的 ForceVLA checkpoint，先改这三个地方：

文件：

`/home/hanyu/Code/factr_ws/inference/config_remote_forcevla_wipe_board.yaml`

### 必改项

在 `remote_server` 下改：

- `policy_config`
- `checkpoint_dir`

在 `recording` 下改：

- `remote_dir`

通常 `remote_dir` 直接写成：

```text
<checkpoint_dir>/recordings
```

## 什么时候只改 config 就够

如果只是下面这种情况：

- checkpoint 换了
- 远端 policy config 名字换了
- 录像上传目录要跟着换

那么只改：

- `inference/config_remote_forcevla_wipe_board.yaml`

就够了。

## 什么时候必须改代码

如果新 checkpoint 的训练输入格式变了，就不能只改 config。

常见触发条件：

- 从 `ee_pose` 模型切到 `joint` 模型
- 从两视角切到三视角
- 图像 key 名字不一样
- 输出 action 维度变了

这类情况需要看：

- `inference/forcevla_policy.py`
- `inference/run_forcevla_wipe_board_inference.py`

## 当前本地代码已经适配了什么

### 1. joint 输入

当前本地 client 已经支持把机器人关节状态放进 payload：

- key: `observation.state.q`

### 2. 第三视角输入

当前本地 client 已经支持通过配置里的：

- `forcevla.right_camera`

把第三路图像也放进 payload。

### 3. 输出动作格式

当前 runner 仍然假设模型返回：

```text
[x, y, z, roll, pitch, yaw, gripper]
```

也就是：

- `forcevla.action_dim` 现在固定按 `7` 用
- 本地执行层按 `xyz+rpy+gripper` 解析

如果你以后换到 joint-space action 模型，就必须同时改 action parsing 和执行逻辑。

## 当前 observation payload 里有什么

本地最终发给远端的核心字段有：

- `side_1`
- `wrist`
- `side_2`，如果配置了 `right_camera`
- `observation.state.q`，如果本地提供了 joint state
- `observation.state.ee_pose`
- `observation.state.gripper_state`
- `observation.state.wrench_filtered_chunk`
- `observation.state.wrench_chunk_valid_len`
- `prompt`

注意：不同 checkpoint 不一定都会用到这些字段，但本地现在已经可以发这些内容。

## 推荐的换 checkpoint 检查顺序

建议你每次换新 checkpoint 都按这个顺序做：

1. 确认 checkpoint 目录在 `a100-062` 上存在
2. 确认对应的 `policy_config` 名字在 `/data/ForceVLA/src/openpi/training/config.py` 里存在
3. 改本地 config 里的：
   - `remote_server.policy_config`
   - `remote_server.checkpoint_dir`
   - `recording.remote_dir`
4. 判断新 checkpoint 用的是：
   - `observation.state.q`
   - 还是 `observation.state.ee_pose`
5. 判断它要几路图像：
   - 两路
   - 还是三路
6. 如果 schema 不同，改 `forcevla_policy.py`
7. 用 dummy infer 先测一次
8. 最后再跑真实机器人推理

## 常见报错与对应含义

### 1. `KeyError: 'observation.state.q'`

含义：

- 远端 checkpoint 期待 joint state
- 但本地没有发 `observation.state.q`

处理：

- 检查 checkpoint 是否是 joint 模型
- 检查本地 payload 是否传了 `q`

### 2. 缺图像 key

含义：

- 远端 checkpoint 期待更多视角
- 本地没有发对应的 camera key

处理：

- 检查训练配置里 `base_image_key / left_wrist_image_key / right_image_key`
- 检查本地 config 里的 `camera_order / right_camera`

### 3. action 维度不匹配

含义：

- 本地 `forcevla.action_dim` 和远端输出不一致
- 或者本地 action parsing 逻辑不适配当前模型

处理：

- 先做 dummy infer 看实际输出 shape
- 再决定是否要改 config 或本地执行逻辑

### 4. 本地 `18000` 开着但连不上

含义：

- 可能 tunnel 还在，但后面不是健康 websocket
- 或者远端 `8000` 服务已经换了/挂了

处理：

- 查本地 `18000`
- 查远端 `8000`
- 查远端 log

## 常用检查命令

### 远端 `8000` 是否在监听

```bash
ssh a100-062 "ss -ltnp '( sport = :8000 )' || true"
```

### 远端日志

```bash
ssh a100-062 "tail -n 80 /tmp/forcevla_wipe_board_8000.log"
```

### 本地 `18000` 是否打开

```bash
python3 -c "import socket; s=socket.socket(); s.settimeout(2.0); print(int(s.connect_ex(('127.0.0.1', 18000)) == 0))"
```

## 手动启动方式

正常不需要，但调试时有用。

### 1. 手动在 062 上起 server

```bash
ssh a100-062 "cd /data/ForceVLA && nohup /data/miniconda3-yanzeyu/envs/forcevla/bin/python scripts/serve_policy.py \
  --port 8000 \
  policy:checkpoint \
  --policy.config=forcevla_wipe_board_joint_3view_lora_traverse \
  --policy.dir=/data/ForceVLA/checkpoints/forcevla_wipe_board_joint_3view_lora_traverse/wipe_board_joint_3view_lora_traverse_20260420_1955/49999 \
  >/tmp/forcevla_wipe_board_8000.log 2>&1 < /dev/null &"
```

### 2. 手动在本机起 tunnel

```bash
ssh -f -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 \
  -L 18000:127.0.0.1:8000 a100-062 -N
```

### 3. 再运行本地 runner

```bash
python /home/hanyu/Code/factr_ws/inference/run_forcevla_wipe_board_inference.py \
  -c /home/hanyu/Code/factr_ws/inference/config_remote_forcevla_wipe_board.yaml
```

## 最小修改清单

如果你以后自己改，最少按这个清单走：

1. 改 `config_remote_forcevla_wipe_board.yaml`
2. 先改：
   - `remote_server.policy_config`
   - `remote_server.checkpoint_dir`
   - `recording.remote_dir`
3. 确认新 checkpoint 是：
   - joint 模型还是 ee_pose 模型
   - 2-view 还是 3-view
4. 如果 schema 变了，再改：
   - `forcevla_policy.py`
   - 必要时改 `run_forcevla_wipe_board_inference.py`
5. 先 dummy infer 验证
6. 最后再跑机器人
