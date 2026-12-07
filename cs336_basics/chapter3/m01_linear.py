# 01 — Linear & Parameter Initialization | Assignment 1, Version 26.0.3, §3.3.1–3.3.2
# 历史来源: https://github.com/yza-thu-eiri/Infra/blob/master/phase1_training_principle/03_micrograd_rewrite.py
# 验收: uv run pytest -k test_linear
# 原有实现仅整理；TODO 由学生自行完成。尚未运行 CS336 测试。
# TODO: 尚无满足接口的张量级 Linear；历史 Neuron/Layer 为标量实现，仅供复习。
# TODO: 检查 nn.Module / nn.Parameter、权重方向、无 bias、device/dtype、官方截断正态初始化。
# TODO: 由本人完成 Linear 和 tests/adapters.py::run_linear。

# class Neuron:
#     def __init__(self, n_inputs: int):
#         self.w = [Value(random.uniform(-3, 3)) for _ in range(n_inputs)]
#         self.b = Value(random.uniform(-3, 3))
#
#     def __call__(self, x):
#         act = self.b
#         for wi, xi in zip(self.w, x):
#             act = act + wi * xi
#         return act.tanh()
#
#     def parameters(self):
#         return self.w + [self.b]
#
#
# class Layer:
#     def __init__(self, n_inputs: int, n_outputs: int):
#         self.neurons = [Neuron(n_inputs) for _ in range(n_outputs)]
#
#     def __call__(self, x):
#         outs = [neuron(x) for neuron in self.neurons]
#         return outs[0] if len(outs) == 1 else outs
#
#     def parameters(self):
#         return [p for neuron in self.neurons for p in neuron.parameters()]
#

# 历史 TinyGPT 中的 Linear 调用（内置模块，本次不能直接使用）：
#         self.query = nn.Linear(n_embd, head_size, bias=False)
#         self.key = nn.Linear(n_embd, head_size, bias=False)
#         self.value = nn.Linear(n_embd, head_size, bias=False)
#         self.proj = nn.Linear(head_size, n_embd, bias=False)
