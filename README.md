# 英伟达脚本转昇腾.skill

Codex Skill：把 NVIDIA/CUDA PyTorch 训练、评测、启动脚本适配到华为昇腾 NPU/CANN/torch_npu/HCCL。

核心原则：**只做运行环境适配，不改算法逻辑、模型结构、数据切分、loss、metric 和训练超参。**

## 安装

把本仓库放到 Codex skills 目录：

Windows:

```powershell
C:\Users\<用户名>\.codex\skills\ascend-training-port
```

macOS / Linux:

```bash
~/.codex/skills/ascend-training-port
```

确保结构如下：

```text
ascend-training-port/
  SKILL.md
  README.md
  agents/
  references/
  scripts/
```

安装后重启 Codex 或开启新对话。

## 使用

在 Codex 中输入：

```text
Use $ascend-training-port to convert this CUDA/NVIDIA training workflow to stable Ascend NPU launch scripts while preserving the experiment.
```

中文也可以：

```text
请使用 $ascend-training-port，把这个 CUDA 训练脚本适配到昇腾 NPU。不要修改算法逻辑、模型结构、loss、metric、数据切分和训练超参。
```

## 它会做什么

- 扫描 CUDA/NCCL/device 假设
- 将 CUDA/NCCL 运行方式适配为 NPU/HCCL
- 生成昇腾启动脚本
- 保留 epoch、lr、optimizer、batch 语义、seed、fold、patience 等实验配置
- 给出启动命令、日志路径、结果路径和改动说明

## 辅助扫描

```bash
python scripts/scan_cuda_patterns.py <repo-or-file>
```

用于定位：

- `torch.cuda`
- `.cuda()`
- `CUDA_VISIBLE_DEVICES`
- `nccl`
- `torchrun`
- `pin_memory`
- `batch_size / epochs / lr`

## 禁止事项

Agent 不应修改：

- 模型结构
- loss / metric
- 数据切分 / seed / fold
- epoch / learning rate / optimizer / scheduler / patience
- hidden size / dropout / 层数 / patch 定义

如果昇腾上跑不动，应报告 blocker，而不是悄悄改算法或超参。
