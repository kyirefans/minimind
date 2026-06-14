# 起点：已手敲 RMSNorm 与 RoPE/YaRN，下一单元是 GQA

用户正跟随视频课程"跟敲"实现 MiniMind 风格 LLM。截至目前已亲手写过：

- **RMSNorm**（`torch_methods/rmsnorm.py` 探索 `rsqrt`/`ones`；`model/model.py` 里有 `RMSNorm` 类雏形）。
- **RoPE + YaRN 缩放**（`model/model.py` 的 `precompute_freqs`、`apply_rotary_pos_emb`，含 `rotate_half`；`torch_methods/rope.py` 探索 `outer`/`cat`/`unsqueeze`）。

config (`MokioMindConfig`) 已就位：`num_attention_heads=8`、`num_key_value_heads=2`、`head_dim=hidden_size/num_heads=64`、`flash_attention=True`。即 GQA 的分组已在配置层定好（8 个 Q 头 / 2 个 KV 头 → group size 4），但**注意力模块本体尚未实现**。

**对后续的意义**：用户的 ZPD 落在"把已会的 RoPE 接进一个带 GQA 的注意力模块"。所以 GQA 这一课应紧扣他自己的 config 数字（8/2），并落到 `repeat_kv` 这一步代码上，而不是泛讲注意力。已掌握张量基操（`outer`/`cat`/`unsqueeze`/`expand`），可直接用形状推导来讲。

注意：`model.py` 里 `RMSNorm` 当前写成了 `def _init_`（单下划线）而非 `__init__`——尚未确认用户是否已知此 bug，暂不主动改其学习代码，留待其自测时发现。
