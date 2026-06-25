在 `a100-062` 上跑。当前两个正在 serve 的进程会占 GPU，训练前建议先停掉对应推理服务，或者换空闲 GPU。

**ForceVLA 训练命令**
```bash
ssh a100-062

cd /data/ForceVLA
mkdir -p logs

CUDA_VISIBLE_DEVICES=0,1,2,3 \
XLA_PYTHON_CLIENT_PREALLOCATE=false \
PYTHONPATH=/data/ForceVLA/src:/data/ForceVLA/packages/openpi-client/src \
/data/miniconda3-yanzeyu/envs/forcevla/bin/python -u scripts/train.py \
  forcevla_wipe_board_root_4gpu \
  --exp-name joint_qcmd_wrench_fixed_4gpu_$(date +%Y%m%d_%H%M%S) \
  > logs/train_forcevla_wipe_board_root_4gpu_joint_qcmd_$(date +%Y%m%d_%H%M%S).log 2>&1
```

**TA-VLA 训练命令**
```bash
ssh a100-062

cd /data/TA-VLA
mkdir -p logs

CUDA_VISIBLE_DEVICES=4,5,6,7 \
XLA_PYTHON_CLIENT_PREALLOCATE=false \
PYTHONPATH=/data/TA-VLA/src:/data/TA-VLA/packages/openpi-client/src \
/data/miniconda3-yanzeyu/envs/forcevla/bin/python -u scripts/train.py \
  pi0_lora_wipe_board_wrench_history_root_4gpu \
  --exp-name joint_qcmd_root_4gpu_$(date +%Y%m%d_%H%M%S) \
  > logs/train_tavla_wipe_board_root_4gpu_joint_qcmd_$(date +%Y%m%d_%H%M%S).log 2>&1
```

如果要复现当前已经推理用的 checkpoint，exp name 分别是：

```text
ForceVLA: joint_qcmd_wrench_fixed_4gpu_20260508_200253
TA-VLA:   joint_qcmd_root_4gpu_20260508_194203
```

但不要直接用同名重新训练，除非加 `--resume` 继续训，或者加 `--overwrite` 覆盖旧 checkpoint。

ifconfig如下：hanyu@gn:~/Code/factr_ws/inference$ ifconfig
docker0: flags=4099<UP,BROADCAST,MULTICAST>  mtu 1500
        inet 172.17.0.1  netmask 255.255.0.0  broadcast 172.17.255.255
        ether 3a:a8:30:04:9e:66  txqueuelen 0  (Ethernet)
        RX packets 0  bytes 0 (0.0 B)
        RX errors 0  dropped 0  overruns 0  frame 0
        TX packets 0  bytes 0 (0.0 B)
        TX errors 0  dropped 0 overruns 0  carrier 0  collisions 0

enp4s0: flags=4163<UP,BROADCAST,RUNNING,MULTICAST>  mtu 1500
        inet 192.168.151.71  netmask 255.255.0.0  broadcast 192.168.255.255
        inet6 fe80::27b5:252:49b6:c19d  prefixlen 64  scopeid 0x20<link>
        ether 10:ff:e0:c2:5b:d9  txqueuelen 1000  (Ethernet)
        RX packets 50731464  bytes 25303098910 (25.3 GB)
        RX errors 0  dropped 10  overruns 0  frame 0
        TX packets 47333139  bytes 31344979727 (31.3 GB)
        TX errors 0  dropped 0 overruns 0  carrier 0  collisions 0

enx6c1ff7b969a4: flags=4163<UP,BROADCAST,RUNNING,MULTICAST>  mtu 1500
        inet 192.168.1.64  netmask 255.255.255.0  broadcast 192.168.1.255
        ether 6c:1f:f7:b9:69:a4  txqueuelen 1000  (Ethernet)
        RX packets 0  bytes 0 (0.0 B)
        RX errors 0  dropped 0  overruns 0  frame 0
        TX packets 0  bytes 0 (0.0 B)
        TX errors 0  dropped 0 overruns 0  carrier 0  collisions 0

lo: flags=73<UP,LOOPBACK,RUNNING>  mtu 65536
        inet 127.0.0.1  netmask 255.0.0.0
        inet6 ::1  prefixlen 128  scopeid 0x10<host>
        loop  txqueuelen 1000  (Local Loopback)
        RX packets 221942541  bytes 97184302292 (97.1 GB)
        RX errors 0  dropped 0  overruns 0  frame 0
        TX packets 221942541  bytes 97184302292 (97.1 GB)
        TX errors 0  dropped 0 overruns 0  carrier 0  collisions 0

## 2026-05-15 四个 cucumber 远端推理服务

a100-062 当前服务映射：

```text
ForceVLA slice_cucumber_mix: remote 8000 -> local 18000
TA-VLA   slice_cucumber_mix: remote 8001 -> local 18001
ForceVLA peel_cucumber_mix:  remote 8002 -> local 18002
TA-VLA   peel_cucumber_mix:  remote 8003 -> local 18003
```

本地真机推理命令：

```bash
cd /home/hanyu/Code/factr_ws
python inference/run_forcevla_wipe_board_inference.py \
  -c inference/config_remote_forcevla_slice_cucumber_mix.yaml
```

```bash
cd /home/hanyu/Code/factr_ws
python inference/run_tavla_wipe_board_inference.py \
  -c inference/config_remote_tavla_slice_cucumber_mix.yaml
```

```bash
cd /home/hanyu/Code/factr_ws
python inference/run_forcevla_wipe_board_inference.py \
  -c inference/config_remote_forcevla_peel_cucumber_mix.yaml
```

```bash
cd /home/hanyu/Code/factr_ws
python inference/run_tavla_wipe_board_inference.py \
  -c inference/config_remote_tavla_peel_cucumber_mix.yaml
```

小步测试可以在任意命令后加：

```bash
-n 1 -s 500
```

## 2026-05-19 TA-VLA peel_cucumber_mix 末端远端推理服务

a100-062 当前服务映射：

```text
TA-VLA peel_cucumber_mix ee: remote 8001 -> local 18001
```

本地真机推理命令：

```bash
cd /home/hanyu/Code/factr_ws
python inference/run_tavla_wipe_board_inference.py \
  -c inference/config_remote_tavla_peel_cucumber_mix_ee.yaml
```

小步测试：

```bash
cd /home/hanyu/Code/factr_ws
python inference/run_tavla_wipe_board_inference.py \
  -c inference/config_remote_tavla_peel_cucumber_mix_ee.yaml \
  -n 1 -s 500
```

## 2026-05-19 a100-062 上的 peel_cucumber_mix 末端推理服务

当前本地配置映射：

```text
ForceVLA peel_cucumber_mix ee: a100-062:8000 -> localhost:18000
TA-VLA   peel_cucumber_mix ee: a100-062:8001 -> localhost:18001
```

本地真机推理命令：

```bash
cd /home/hanyu/Code/factr_ws
python inference/run_forcevla_wipe_board_inference.py \
  -c inference/config_remote_forcevla_peel_cucumber_mix_ee.yaml
```

```bash
cd /home/hanyu/Code/factr_ws
python inference/run_tavla_wipe_board_inference.py \
  -c inference/config_remote_tavla_peel_cucumber_mix_ee.yaml
```

## 2026-05-17 ForceVLA pivot_box 末端远端推理服务

a100-062 当前监听：

```text
ForceVLA pivot_box ee: remote 8000 -> local 18000
```

本地真机推理命令：

```bash
cd /home/hanyu/Code/factr_ws
python inference/run_forcevla_wipe_board_inference.py \
  -c inference/config_remote_forcevla_pivot_box_ee.yaml
```

小步测试：

```bash
cd /home/hanyu/Code/factr_ws
python inference/run_forcevla_wipe_board_inference.py \
  -c inference/config_remote_forcevla_pivot_box_ee.yaml \
  -n 1 -s 500
```

## 2026-05-18 两个末端远端推理服务

a100-062 当前服务映射：

```text
ForceVLA peel_cucumber_mix ee: remote 8000 -> local 18000
TA-VLA   pivot_box ee:          remote 8001 -> local 18001
```

本地真机推理命令：

```bash
cd /home/hanyu/Code/factr_ws
python inference/run_forcevla_wipe_board_inference.py \
  -c inference/config_remote_forcevla_peel_cucumber_mix_ee.yaml
```

```bash
cd /home/hanyu/Code/factr_ws
python inference/run_tavla_wipe_board_inference.py \
  -c inference/config_remote_tavla_pivot_box_ee.yaml
```

小步测试可以在任意命令后加：

```bash
-n 1 -s 500
```
