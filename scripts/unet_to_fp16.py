"""把一个 diffusers unet 目录（config.json + diffusion_pytorch_model.safetensors）存成 fp16 副本（2026-11-17，SDXL 阶段模型省磁盘：10.3GB → 5.1GB）。
    python scripts/unet_to_fp16.py <src_unet_dir> <dst_unet_dir>
"""
import os
import shutil
import sys

import torch
from safetensors.torch import load_file, save_file

src, dst = sys.argv[1], sys.argv[2]
os.makedirs(dst, exist_ok=True)
sd = load_file(os.path.join(src, "diffusion_pytorch_model.safetensors"))
save_file({k: v.to(torch.float16) if v.is_floating_point() else v for k, v in sd.items()},
          os.path.join(dst, "diffusion_pytorch_model.safetensors"), metadata={"format": "pt"})
shutil.copy(os.path.join(src, "config.json"), os.path.join(dst, "config.json"))
print(f"{src} -> {dst} (fp16, {len(sd)} tensors)")
