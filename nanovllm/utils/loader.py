"""从 safetensors 文件加载模型权重。

【权重打包（weight packing）】HF 官方权重是"按算子分开存"的（q_proj /
k_proj / v_proj、gate_proj / up_proj 各自独立）。推理引擎为了减少 GEMM
次数，会在内存里把它们合并成一个大参数（qkv_proj、gate_up_proj）。
加载时就按 packed_modules_mapping 这份映射，把每个原始权重切分后写入
合并参数的对应位置。每个参数上挂的 weight_loader 负责"怎么写"，
TP 场景下还包含按 rank 切分的逻辑（见 layers/linear.py）。
"""
import os
from glob import glob
import torch
from torch import nn
from safetensors import safe_open


def default_weight_loader(param: nn.Parameter, loaded_weight: torch.Tensor):
    param.data.copy_(loaded_weight)


def load_model(model: nn.Module, path: str):
    packed_modules_mapping = getattr(model, "packed_modules_mapping", {})
    for file in glob(os.path.join(path, "*.safetensors")):
        with safe_open(file, "pt", "cpu") as f:
            for weight_name in f.keys():
                for k in packed_modules_mapping:
                    if k in weight_name:
                        v, shard_id = packed_modules_mapping[k]
                        param_name = weight_name.replace(k, v)
                        param = model.get_parameter(param_name)
                        weight_loader = getattr(param, "weight_loader")
                        weight_loader(param, f.get_tensor(weight_name), shard_id)
                        break
                else:
                    param = model.get_parameter(weight_name)
                    weight_loader = getattr(param, "weight_loader", default_weight_loader)
                    weight_loader(param, f.get_tensor(weight_name))
