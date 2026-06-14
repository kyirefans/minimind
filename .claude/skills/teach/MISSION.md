# Mission: 从零手敲大模型

## Why
跟着视频课程，逐行手敲实现一个可训练、可推理的小型 LLM。
目标不是"用"大模型，而是亲手写出每一个组件，直到能脱离课程独立讲清楚、改得动、调得通整条 Transformer。

## 路线（Roadmap）
严格跟随 **MiniMind**（[jingyaogong/minimind](https://github.com/jingyaogong/minimind)）这套：从零训练 64M 小参数 LLM，结构对齐 Qwen3 生态（Dense + MoE），完整流水线为
**Pretrain → SFT → LoRA → RLHF-DPO → 蒸馏**。本仓库 (`model/model.py` 的 `MokioMindConfig`) 即在复刻这套结构。
当前进度：模型结构阶段，已完成 RMSNorm、RoPE/YaRN，**正在做 GQA 注意力**。

## Success looks like
- 能从零写出一个完整的 decoder-only Transformer 块：RMSNorm → GQA 注意力（含 RoPE）→ SwiGLU FFN（含 MoE 变体），并解释每一步的张量形状。
- 拿到 MiniMind / Qwen3 风格的模型代码，能逐行讲清"它在干什么、为什么这么写"。
- 走通 MiniMind 流水线的第一段：完成一次 pretrain 前向 + 反向，并能解释 loss 怎么算；之后能续上 SFT。
- 遇到 bug 时能靠对原理的理解定位，而不是靠回退到课程视频。

## Constraints
- 学习方式：跟视频课程"跟敲"为主——所以每节课要紧贴"我下一步要敲的代码"，而不是抽象理论。
- 语言：技术名词用英文，讲解用中文。
- 代码栈：Python 3.12 + PyTorch + transformers，包管理用 uv。
- 偏好桌面端可打开的 HTML 课程，便于回看。

## Out of scope（暂时不追）
- 分布式训练 / 多卡（DeepSpeed、FSDP）——先把单机单卡的原理吃透。
- 推理部署优化（vLLM、量化、kernel 融合）——KV cache 的"原理"要学，工程加速暂不展开。
- 从头训练 tokenizer——先用现成的。
