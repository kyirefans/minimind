# 从零手敲大模型 Resources

## Knowledge

- [Repo: MiniMind — jingyaogong/minimind](https://github.com/jingyaogong/minimind) ⭐ **路线主线**
  本学习路线的总纲：从零训练 64M LLM，结构对齐 Qwen3，流水线 Pretrain→SFT→LoRA→DPO→蒸馏。其 `model/model_minimind.py` 是"跟敲"的参考实现，`repeat_kv` 用的正是 expand+reshape 写法。Use for: 对照自己写的每个模块、确认下一步该敲什么。
- [Paper: "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints" — Ainslie et al., EMNLP 2023](https://arxiv.org/abs/2305.13245)
  GQA 的原始论文，第一手定义。Use for: 搞清 MHA / MQA / GQA 三者关系、GQA 为什么能"质量接近 MHA、速度接近 MQA"。**当前单元(GQA)的首要来源。**
- [Article: "Understanding Grouped-Query Attention: A Practical Guide with PyTorch Implementation" — Saeed Mehrang (Medium)](https://medium.com/@saeed.mehrang/understanding-grouped-query-attention-a-practical-guide-with-pytorch-implementation-9e3f9f26bb79)
  把 GQA 落到 PyTorch 张量形状与 `repeat_interleave` 的实操指南。Use for: 写注意力模块时核对 Q/K/V 形状、group size 计算。
- [Article: "Understanding Llama2: KV Cache, Grouped Query Attention, Rotary Embedding and More"](https://plainenglish.io/blog/understanding-llama2-kv-cache-grouped-query-attention-rotary-embedding-and-more-9a79bd)
  把 KV cache、GQA、RoPE 串在一起讲。Use for: 理解 GQA 省的到底是哪部分显存（KV cache）。

## Wisdom (Communities)
- [r/LocalLLaMA](https://reddit.com/r/LocalLLaMA) — 高信号社区，大量从零实现/复现讨论。Use for: 实现卡壳、对照别人的注意力写法。
- [Hugging Face Forums](https://discuss.huggingface.co/) — Use for: transformers 库相关的具体报错与 API 用法。

## Gaps
- MiniMind 这套 `repeat_kv`（expand+reshape 写法）的最佳"讲解"就是其源码本身；外部第三方中文讲解多用 LLaMA 的 `repeat_interleave`，两者语义等价，用作类比。
