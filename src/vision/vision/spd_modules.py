

import torch
import torch.nn as nn

class SPD(nn.Module):
    """Space-to-Depth: (B, C, H, W) -> (B, 4C, H/2, W/2)。"""

    def __init__(self):
        super().__init__()

    def forward(self, x):
        return torch.cat(
            [x[..., ::2, ::2], x[..., 1::2, ::2],
             x[..., ::2, 1::2], x[..., 1::2, 1::2]], dim=1)

class SPDConv(nn.Module):
    """SPD + stride-1 卷积，等效替代 stride-2 卷积的下采样。"""

    def __init__(self, c1, c2, k=3):
        super().__init__()
        self.spd = SPD()
        self.conv = nn.Conv2d(c1 * 4, c2, k, 1, k // 2, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(self.bn(self.conv(self.spd(x))))

    def forward_fuse(self, x):
        return self.act(self.conv(self.spd(x)))

    def fuse_convs(self):
        """与 ultralytics 的 Conv 接口对齐（导出/融合时调用）。"""
        pass

def register():
    '把 SPDConv 注册进 ultralytics.nn.tasks.parse_model，使 yaml 里的'
    import inspect

    import ultralytics.nn.tasks as tasks

    tasks.SPDConv = SPDConv
    if getattr(tasks.parse_model, "_vision_spd_registered", False):
        return

    src = inspect.getsource(tasks.parse_model)
    if "SPDConv" in src:
        return

    anchor = "base_modules = frozenset("
    i = src.index(anchor)
    j = src.index("{", i)
    patched = src[:j + 1] + "\n            SPDConv," + src[j + 1:]

    ns = dict(tasks.__dict__)
    exec(compile(patched, "<spd_patched_parse_model>", "exec"), ns)
    tasks.parse_model = ns["parse_model"]
    tasks.parse_model._vision_spd_registered = True

def apply_spd(model, layer_ids=(0, 1, 3, 5, 7), verbose=True):
    '把 DetectionModel 的 backbone stride-2 Conv 原位替换为 SPDConv。'
    import copy

    layers = model.model
    layer_ids = tuple(layer_ids)
    if len(set(layer_ids)) != len(layer_ids):
        raise ValueError("duplicate SPD layer index")
    cfg = copy.deepcopy(getattr(model, "yaml", None))
    for idx in layer_ids:
        if not isinstance(idx, int) or idx < 0 or idx >= len(layers):
            raise ValueError("invalid SPD layer index")
        old = layers[idx]
        if not isinstance(old, SPDConv):
            conv = getattr(old, "conv", None)
            if (not isinstance(conv, nn.Conv2d) or conv.stride != (2, 2)
                    or conv.kernel_size != (3, 3) or conv.groups != 1
                    or conv.bias is not None or not isinstance(getattr(old, "bn", None), nn.BatchNorm2d)):
                raise ValueError(f"layer {idx} is not an unfused stride-2 Conv")
        if cfg is not None:
            backbone = cfg.get("backbone", [])
            if idx >= len(backbone) or backbone[idx][2] not in ("Conv", "SPDConv"):
                raise ValueError(f"layer {idx} has incompatible YAML metadata")
            entry = backbone[idx]
            backbone[idx] = [entry[0], entry[1], "SPDConv", [entry[3][0]]]

    for idx in layer_ids:
        old = layers[idx]
        if isinstance(old, SPDConv):
            continue
        c1, c2 = old.conv.in_channels, old.conv.out_channels
        new = SPDConv(c1, c2, k=3).to(device=old.conv.weight.device, dtype=old.conv.weight.dtype)
        with torch.no_grad():
            new.conv.weight.copy_(torch.cat([old.conv.weight / 2.0] * 4, dim=1))
            new.bn.load_state_dict(old.bn.state_dict())
        new.train(old.training)
        for attr in ("f", "i"):
            if hasattr(old, attr):
                setattr(new, attr, getattr(old, attr))
        new.type = "vision.spd_modules.SPDConv"
        new.np = sum(p.numel() for p in new.parameters())
        layers[idx] = new
        if verbose:
            print(f"  layer {idx}: Conv({c1}->{c2},s2) -> SPDConv({c1}->{c2})")
    if cfg is not None:
        model.yaml = cfg
    return model
