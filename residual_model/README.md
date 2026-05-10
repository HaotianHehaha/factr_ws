# FACTR Residual Model

Train a residual MLP from `sample_intervention_residual_dataset.py` outputs.

## Expected Data

The training HDF5 should contain:

```text
samples/force_history_wrench_filtered
samples/future_ref_force
samples/future_base_action
samples/past_force_error
samples/state
samples/delta_action_label
```

The stats JSON should come from `compute_residual_sample_stats.py`.

## Run

Use a Python environment with `torch`, `h5py`, `PyYAML`, and `safetensors`.

```bash
python /home/hanyu/Code/factr_ws/residual_model/train_residual_mlp.py \
  --config /home/hanyu/Code/factr_ws/residual_model/configs/residual_mlp.yaml
```

`factr_ws/.venv` currently has `h5py` and `PyYAML`, but not `torch` or `safetensors`.

## Model

```text
force_history_wrench_filtered [B, 60, 6]
  -> flatten [B, 360]
  -> frozen ft_encoder MLP [B, 256]
  -> Linear [B, 64]

future_ref_force   [B, 6, 6] -> flatten [B, 36]
future_base_action [B, 6, 7] -> flatten [B, 42]
past_force_error   [B, 9, 6] -> flatten [B, 54]
state              [B, 7]

concat -> [B, 203]
3 hidden-layer MLP -> [B, 42]
```

The target is normalized `samples/delta_action_label` flattened to `[B, 42]`.

