# HG-Dagger Residual Model Workflow

本文档说明从 HG-Dagger 采集 intervention HDF5，到构建 residual model 训练数据、训练 residual model，再到用 `run_inference_residual_reactive.py` 在线推理的完整流程。

示例任务使用：

```text
/home/hanyu/Code/factr_ws/inference/recordings/wipe_board
```

该目录当前包含多条 `factr_inference_intervention_episode/v1` HDF5，例如：

```text
intervention_0003_20260510_200348.h5
intervention_0005_20260510_200506.h5
intervention_0006_20260510_201001.h5
intervention_0009_20260510_201207.h5
intervention_0010_20260510_201342.h5
intervention_0011_20260510_201507.h5
intervention_0016_20260510_202049.h5
```

## 1. 数据流总览

整体流程：

```text
run_inference_record_intervention.py
  -> 原始 HG-Dagger intervention HDF5

sample_intervention_residual_dataset.py
  -> residual sample HDF5

compute_residual_sample_stats.py
  -> residual sample stats JSON

train_residual_mlp.py
  -> residual model checkpoint .pt

run_inference_residual_reactive.py
  -> 在线 base policy + residual correction 推理
```

关键文件：

```text
采集脚本:
  /home/hanyu/Code/factr_ws/inference/run_inference_record_intervention.py

采样脚本:
  /home/hanyu/Code/factr_ws/inference/sample_intervention_residual_dataset.py

统计脚本:
  /home/hanyu/Code/factr_ws/inference/compute_residual_sample_stats.py

训练入口:
  /home/hanyu/Code/factr_ws/residual_model/train_residual_mlp.py

训练配置:
  /home/hanyu/Code/factr_ws/residual_model/configs/residual_mlp.yaml

推理入口:
  /home/hanyu/Code/factr_ws/inference/run_inference_residual_reactive.py

推理配置:
  /home/hanyu/Code/factr_ws/inference/config_remote_joint_residual_reactive.yaml
```

## 2. 采集 HG-Dagger Intervention HDF5

采集脚本会在 base policy 推理过程中记录：

```text
cameras/
control/
force_sensor/
policy/
teleop/
```

其中 residual 训练主要使用：

```text
control/is_human_intervention
control/timestamp_us
control/policy_chunk_index
control/policy_action_index
control/policy_force_pred
control/policy_q_target
control/executed_q_cmd
control/q_follower
force_sensor/timestamp_us
force_sensor/wrench_filtered
```

采集 wipe board 示例：

```bash
cd /home/hanyu/Code/factr_ws/inference
uv run run_inference_record_intervention.py -c config_remote_joint.yaml 
```

注意事项：

```text
1. 采集前需要启动 robot/teleop/base policy 所需服务。
2. config_remote_joint.yaml 里需要确认 genie.prompt、genie.domain_name、camera_order、force response 等配置正确。
3. run_inference_record_intervention.py 会连接 teleop relay，用 teleop active_mode 标记 human intervention。
4. 保存后脚本会询问是否保留 episode。
```

原始 HDF5 的 intervention 样本锚点是：

```text
control/is_human_intervention == true
```

## 3. 从 HDF5 构建 Residual Sample 数据集

脚本：

```text
/home/hanyu/Code/factr_ws/inference/sample_intervention_residual_dataset.py
```

该脚本可以输入单个 HDF5，也可以输入一个文件夹。输入文件夹时会扫描 `.h5/.hdf5`，自动跳过不是 intervention episode 格式的 HDF5。

wipe board 示例：

```bash
uv run sample_intervention_residual_dataset.py \
  /home/hanyu/Code/factr_ws/inference/recordings/wipe_board \
  --t0 3 \
  --force-history-len 60 \
  --ema-alpha 0.2 \
  -o /home/hanyu/Code/factr_ws/inference/recordings/wipe_board/wipe_board_residual_samples_t03.h5
```

参数含义：

```text
--t0 3
  令 T0=3，因此未来 horizon = 2*T0 = 6，过去 force error 长度 = 3*T0 = 9。

--force-history-len 60
  每个样本取当前 timestamp 之前最近 60 帧 filtered FT。

--ema-alpha 0.2
  对 past_force_error 做 causal EMA 平滑。设为 1.0 可关闭平滑。
```

输出 HDF5 顶层结构：

```text
anchor/
samples/
source/
```

对于 `T0=3`，`samples/` 里包含：

```text
samples/force_history_wrench_filtered: [N, 60, 6]
samples/future_ref_force:              [N, 6, 6]
samples/future_base_action:            [N, 6, 7]
samples/past_force_error:              [N, 9, 6]
samples/state:                         [N, 7]
samples/delta_action_label:            [N, 6, 7]
```

字段定义：

```text
force_history_wrench_filtered
  以当前 intervention control timestamp 为 anchor，从 force_sensor/wrench_filtered 取过去最近 60 帧。
  不足 60 帧时在前端复制最早一帧补齐。

future_ref_force
  从 control/policy_force_pred 取当前 policy_chunk_index 内，从 anchor control row 开始的未来 2*T0 步。
  如果当前 chunk 剩余不足，则复制同一个 chunk 的最后一帧补齐。
  不跨到下一个 policy_chunk_index。

future_base_action
  从 control/policy_q_target 取当前 policy_chunk_index 内未来 2*T0 步 joint target。
  补齐规则同 future_ref_force。

past_force_error
  在 control 时间线上取过去 3*T0 步。
  真实力通过 nearest timestamp 从 force_sensor/wrench_filtered 对齐到 control/timestamp_us。
  定义为:
    nearest(force_sensor/wrench_filtered, control/timestamp_us) - control/policy_force_pred
  可通过 --ema-alpha 做 EMA 平滑。

state
  当前 control/q_follower，即当前 7D joint state。

delta_action_label
  训练标签，限制在同一个 policy_chunk_index 内未来 2*T0 步。
  定义为:
    control/executed_q_cmd - control/policy_q_target
  shape 为 [2*T0, 7]。
```

`anchor/` 里保存了调试用索引，例如：

```text
anchor/control_index
anchor/timestamp_us
anchor/policy_chunk_index
anchor/policy_action_index
anchor/future_control_index
anchor/future_valid_count
anchor/past_control_index
anchor/force_history_index
```

## 4. 计算 Residual Sample 归一化统计量

脚本：

```text
/home/hanyu/Code/factr_ws/inference/compute_residual_sample_stats.py
```

统计逻辑：

```text
force_history_wrench_filtered
  不从 residual sample 自身统计。
  使用 LeRobot stats JSON 中 *_ee_ft 的 mean/std。

其他 samples 字段
  从 residual sample HDF5 自身统计，并且只按最后一个 feature 维度保留统计量。
  例如 [N, 6, 7] 会统计成 7D mean/std。
```

wipe board 使用：

```text
/home/hanyu/Code/factr_ws/lerobot_data/wipe_board/meta/wipe_board_stats.json
```

其中 FT 统计 key 是：

```text
wipe_board_ee_ft
```

命令：

```bash
uv run compute_residual_sample_stats.py \
  /home/hanyu/Code/factr_ws/inference/recordings/wipe_board/wipe_board_residual_samples_t03.h5 \
  --ee-ft-stats-json /home/hanyu/Code/factr_ws/lerobot_data/wipe_board/meta/wipe_board_stats.json \
  --ee-ft-key wipe_board_ee_ft \
  -o /home/hanyu/Code/factr_ws/inference/recordings/wipe_board/wipe_board_residual_samples_t03_stats.json
```

输出 JSON 结构：

```text
format
sample_h5
num_samples
t0
horizon
external_stats
sample_fields
samples/
```

其中：

```text
samples/force_history_wrench_filtered/stats/shape: [6]
samples/future_ref_force/stats/shape:              [6]
samples/future_base_action/stats/shape:            [7]
samples/past_force_error/stats/shape:              [6]
samples/state/stats/shape:                         [7]
samples/delta_action_label/stats/shape:            [7]
```

## 5. 训练 Residual Model

训练入口：

```text
/home/hanyu/Code/factr_ws/residual_model/train_residual_mlp.py
```

训练配置：

```text
/home/hanyu/Code/factr_ws/residual_model/configs/residual_mlp.yaml
```

建议为 wipe board 复制一份独立配置：

```bash
cp \
  /home/hanyu/Code/factr_ws/residual_model/configs/residual_mlp.yaml \
  /home/hanyu/Code/factr_ws/residual_model/configs/residual_mlp_wipe_board.yaml
```

然后修改：

```yaml
data:
  sample_h5: /home/hanyu/Code/factr_ws/inference/recordings/wipe_board/wipe_board_residual_samples_t03.h5
  stats_json: /home/hanyu/Code/factr_ws/inference/recordings/wipe_board/wipe_board_residual_samples_t03_stats.json
  val_ratio: 0.1
  seed: 42
  normalize_eps: 1.0e-6

model:
  ft_encoder:
    module_path: /home/hanyu/Code/factr_ws/residual_model/frozen_encoder/ft_encoder_torch.py
    encoder_type: mlp
    checkpoint: /home/hanyu/Code/factr_ws/residual_model/frozen_encoder/action_post_wipe_board_ft_v3_pred/2026_05_09_00_44_25/step_30000/diffusion_pytorch_model.safetensors
    key_prefix: ft_encoder
    input_dim: 360
    output_dim: 256
    freeze: true
    strict_load: true

  force_projection:
    output_dim: 64

  residual_mlp:
    hidden_dims: [256, 256, 256]
    activation: gelu
    dropout: 0.1

training:
  output_dir: /home/hanyu/Code/factr_ws/residual_model/outputs/wipe_board_t03
  device: cuda:0   # 如果当前环境看不到 CUDA，可改为 auto 或 cpu
  batch_size: 128
  num_workers: 4
  epochs: 100
  lr: 3.0e-4
  weight_decay: 1.0e-6
  save_every: 100
```

启动训练：

```bash
cd /home/hanyu/Code/factr_ws/residual_model
uv run train_residual_mlp.py \
  --config configs/residual_mlp_wipe_board.yaml
```

训练输出：

```text
/home/hanyu/Code/factr_ws/residual_model/outputs/wipe_board_t03/
  latest.pt
  best.pt
  epoch_000100.pt
  train_log.jsonl
  used_config.yaml
  source_config.yaml
```

## 6. Residual Model 输入输出细节

Dataset 读取并归一化：

```text
force_history_wrench_filtered: [B, 60, 6]
future_ref_force:              [B, 6, 6]
future_base_action:            [B, 6, 7]
past_force_error:              [B, 9, 6]
state:                         [B, 7]
delta_action_label:            [B, 6, 7]
```

归一化后模型输入：

```text
force_history_wrench_filtered
  [B, 60, 6] -> flatten -> [B, 360]

future_ref_force
  [B, 6, 6] -> flatten -> [B, 36]

future_base_action
  [B, 6, 7] -> flatten -> [B, 42]

past_force_error
  [B, 9, 6] -> flatten -> [B, 54]

state
  [B, 7]
```

模型结构：

```text
force_history_wrench_filtered [B, 360]
  -> frozen FTEncoder(encoder_type=mlp, input_dim=360, output_dim=256)
  -> force feature [B, 256]
  -> Linear(256, 64)
  -> force embedding [B, 64]

其他输入 concat:
  future_ref_force      36
  future_base_action    42
  past_force_error      54
  state                  7
  total                139

最终 concat:
  force embedding 64 + other input 139 = [B, 203]

Residual MLP:
  [B, 203] -> hidden 256 -> hidden 256 -> hidden 256 -> output [B, 42]
```

训练 target：

```text
delta_action_label [B, 6, 7] -> flatten -> [B, 42]
```

loss：

```text
MSE(pred_normalized_delta_q, normalized_delta_action_label)
```

checkpoint `.pt` 中保存的是整个 `ResidualMLPPolicy.state_dict()`，包含：

```text
ft_encoder.*
force_projection.*
mlp.*
```

因此 frozen FT encoder 权重也在训练后的 `.pt` 里。推理时仍需要用相同 config 构建模型，并用 config 中的 stats JSON 做输入归一化和输出反归一化。

## 7. 在线 Residual Reactive 推理

推理入口：

```text
/home/hanyu/Code/factr_ws/inference/run_inference_residual_reactive.py
```

推理配置：

```text
/home/hanyu/Code/factr_ws/inference/config_remote_joint_residual_reactive.yaml
```

为 wipe board 修改关键字段：

```yaml
genie:
  prompt: 'Erase the whiteboard.'
  domain_name: 'wipe_board'

residual:
  enabled: true
  config_path: ../residual_model/configs/residual_mlp_wipe_board.yaml
  checkpoint_path: ../residual_model/outputs/wipe_board_t03/epoch_000100.pt
  device: cuda:0
  horizon: 6
  force_history_len: 60
  past_force_error_len: 9
  delta_clip_rad: 0.08
  apply_scale: 1.0

force_compare:
  response_force_key: force
  feedback_reduce: last
  reactive_step: 3
  reactive_force_error_ema_alpha: 0.2
  reactive_force_error_threshold_n: 0.5
  reactive_actual_fz_threshold_n: 1.0
```

启动推理：

```bash
uv run run_inference_residual_reactive.py \
  -c config_remote_joint_residual_reactive.yaml \
```

在线 residual model 输入构造逻辑：

```text
force_history_wrench_filtered
  来自 sensors.get_wrench_filtered_history() 末尾 60 帧。

future_ref_force
  来自当前 base policy response 的 predicted force chunk。
  从 future_start_idx 开始取 horizon=6 步，不足复制最后一步。

future_base_action
  当前 base policy action chunk 是 pose7+gripper。
  推理脚本先对未来 action 做 IK，得到 joint-space q_targets [6, 7]，作为 future_base_action。

past_force_error
  每执行一个 reactive window 后计算:
    feedback_force_chunk - predicted_force_window
  追加到历史队列，取最近 9 行作为 residual 输入。

state
  当前 robot observation 的 7D q。
```

触发 residual 的条件：

```text
abs(EMA(Fz actual_minus_ref)) > reactive_force_error_threshold_n
或
abs(actual Fz) > reactive_actual_fz_threshold_n
```

触发后：

```text
1. 构造未来 horizon=6 的 residual 输入。
2. residual model 输出 normalized delta_q [6, 7]。
3. 使用 stats JSON 对 delta_action_label 做 unnormalize。
4. 乘 residual.apply_scale。
5. 按 residual.delta_clip_rad 截断。
6. 后续执行时发送:
     q_cmd = base_q_target + residual_delta_q
```

## 8. Wipe Board 一键流程命令汇总

采样 residual 训练数据：

```bash
cd /home/hanyu/Code/factr_ws/inference
uv run run_inference_record_intervention.py -c config_remote_joint.yaml 
```

计算 stats：

```bash
uv run sample_intervention_residual_dataset.py \
  /home/hanyu/Code/factr_ws/inference/recordings/wipe_board \
  --t0 3 \
  --force-history-len 60 \
  --ema-alpha 0.2 \
  -o /home/hanyu/Code/factr_ws/inference/recordings/wipe_board/wipe_board_residual_samples_t03.h5
```

准备训练配置：

```bash
cp \
  /home/hanyu/Code/factr_ws/residual_model/configs/residual_mlp.yaml \
  /home/hanyu/Code/factr_ws/residual_model/configs/residual_mlp_wipe_board.yaml
```

编辑 `residual_mlp_wipe_board.yaml` 后训练：

```bash
cd /home/hanyu/Code/factr_ws/residual_model
uv run train_residual_mlp.py \
  --config configs/residual_mlp_wipe_board.yaml
```

编辑 `config_remote_joint_residual_reactive.yaml` 后推理：

```bash
uv run run_inference_residual_reactive.py -c config_remote_joint_residual_reactive.yaml
```

## 9. 常见检查

检查 sample HDF5 是否没有 `mlp/`：

```bash
/home/hanyu/Code/factr_ws/.venv/bin/python - <<'PY'
import h5py
p = "/home/hanyu/Code/factr_ws/inference/recordings/wipe_board/wipe_board_residual_samples_t03.h5"
with h5py.File(p, "r") as f:
    print(list(f.keys()))
    for k in f["samples"]:
        print(k, f["samples"][k].shape, f["samples"][k].dtype)
PY
```

检查 stats JSON 的字段维度：

```bash
/home/hanyu/Code/factr_ws/.venv/bin/python - <<'PY'
import json
p = "/home/hanyu/Code/factr_ws/inference/recordings/wipe_board/wipe_board_residual_samples_t03_stats.json"
with open(p) as f:
    stats = json.load(f)
for k, v in stats["samples"].items():
    print(k, v["normalizer_source"], v["stats"]["shape"])
PY
```

如果训练时报 CUDA 不可用：

```yaml
training:
  device: auto
```

或：

```yaml
training:
  device: cpu
```

如果推理时报 residual 维度不匹配，优先检查：

```text
1. training config 的 data.stats_json 是否对应当前任务。
2. residual.horizon 是否等于 stats JSON 中 horizon。
3. residual.force_history_len 是否为 60。
4. residual.past_force_error_len 是否为 9。
5. 训练 checkpoint 是否来自同一份 residual_mlp_wipe_board.yaml。
```

