# 教学笔记 / 用户偏好

- **学习模式**：跟视频课程"跟敲"。每节课要紧贴"下一步要敲的代码"，少抽象、多落到张量形状与具体几行实现。
- **语言**：讲解中文，技术名词保留英文（如 GQA、KV cache、head_dim）。
- **代码栈**：Python 3.12 + PyTorch + transformers，uv 管理。运行用 `uv run python <file>`。
- **代码现状**：`model/model.py` 是主战场；`torch_methods/` 是单文件"试验田"（print 验证某个 torch 算子）。这套"先在试验田里玩算子，再写进 model"的习惯很好，可继续沿用。
- **不要替用户改学习代码**：除非他明确要求。发现的 bug 先记录（见 learning-records），让他在自测中自己撞到。
- **工作区位置**：教学产物放在 `.claude/skills/teach/` 下（MISSION/RESOURCES/lessons/...），避免污染模型代码仓库。
- 课程产物为可在浏览器打开的 HTML，放 `lessons/`。
