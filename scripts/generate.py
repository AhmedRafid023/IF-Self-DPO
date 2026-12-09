"""用 SD1.5（可替换 UNet）给一个 prompt 集出图，每条 prompt 一张，第 i 条用种子 seed+i，所有模型种子一致。

例:
  python generate.py --unet base --name base --prompts prompts/pickapic_val.jsonl
  python generate.py --unet mhdang/dpo-sd1.5-text2image-v1 --name dpo --prompts ...
  python generate.py --unet outputs/selfdpo --name selfdpo --prompts ...
--unet 指向一个包含 unet/ 子目录的本地路径或 HF repo。已存在的图片会跳过，可断点续跑。
--sdxl（2026-11-17）：SDXL base + fp16 修正版 VAE，1024×1024；--cfg 不给时 SD1.5 用 7.5、SDXL 用 5.0（diffusers 的默认值）。
  python generate.py --sdxl --unet base --name sdxl_base --prompts ...
  python generate.py --sdxl --unet mhdang/dpo-sdxl-text2image-v1 --name sdxl_dpo --prompts ...
"""
import argparse
import json
import os

import torch
from diffusers import AutoencoderKL, StableDiffusionPipeline, StableDiffusionXLPipeline, UNet2DConditionModel

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # this repository
PROJ = os.environ.get("PROJ", ROOT)  # data, models and outputs (default: this repository)

p = argparse.ArgumentParser()
p.add_argument("--unet", required=True, help="'base'、HF repo id，或含 unet/ 的目录")
p.add_argument("--name", required=True)
p.add_argument("--prompts", required=True)
p.add_argument("--out_root", default=os.path.join(PROJ, "eval_images"))
p.add_argument("--sdxl", action="store_true", help="SDXL base（1024）而不是 SD1.5")
p.add_argument("--base", default=None, help="默认 SD1.5（$SD15）或 SDXL base")
p.add_argument("--steps", type=int, default=50)
p.add_argument("--cfg", type=float, default=None)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--batch", type=int, default=None, help="默认 SD1.5 16、SDXL 4")
p.add_argument("--limit", type=int, default=None, help="只跑前 N 条（冒烟测试用）")
args = p.parse_args()
if args.base is None:
    args.base = "stabilityai/stable-diffusion-xl-base-1.0" if args.sdxl else os.environ.get("SD15", "stable-diffusion-v1-5/stable-diffusion-v1-5")
if args.cfg is None:
    args.cfg = 5.0 if args.sdxl else 7.5
if args.batch is None:
    args.batch = 4 if args.sdxl else 16

prompts = [json.loads(l) for l in open(args.prompts)][: args.limit]
dataset = os.path.splitext(os.path.basename(args.prompts))[0]
out_dir = os.path.join(args.out_root, dataset, args.name)
os.makedirs(out_dir, exist_ok=True)
todo = [r for r in prompts if not os.path.exists(os.path.join(out_dir, f"{r['id']:05d}.png"))]
print(f"{dataset}/{args.name}: {len(prompts) - len(todo)} done, {len(todo)} to generate", flush=True)
if not todo:
    raise SystemExit

extra = {}
if args.unet != "base":
    extra["unet"] = UNet2DConditionModel.from_pretrained(args.unet, subfolder="unet", torch_dtype=torch.float16)
# 关掉 safety checker：否则被判 NSFW 的图会变全黑，拉低所有分数
if args.sdxl:  # SDXL 没有 safety checker；原版 VAE 在 fp16 下会溢出，换 fp16 修正版（和训练一致）
    extra["vae"] = AutoencoderKL.from_pretrained("madebyollin/sdxl-vae-fp16-fix", torch_dtype=torch.float16)
    pipe = StableDiffusionXLPipeline.from_pretrained(args.base, torch_dtype=torch.float16, **extra).to("cuda")
else:
    pipe = StableDiffusionPipeline.from_pretrained(
        args.base, torch_dtype=torch.float16, safety_checker=None, requires_safety_checker=False, **extra
    ).to("cuda")
print(f"{'SDXL' if args.sdxl else 'SD1.5'} {args.base}, unet {args.unet}, {args.steps} steps, cfg {args.cfg}, batch {args.batch}", flush=True)
pipe.enable_xformers_memory_efficient_attention()
pipe.set_progress_bar_config(disable=True)

for s in range(0, len(todo), args.batch):
    chunk = todo[s : s + args.batch]
    gens = [torch.Generator("cuda").manual_seed(args.seed + r["id"]) for r in chunk]
    images = pipe([r["prompt"] for r in chunk], num_inference_steps=args.steps,
                  guidance_scale=args.cfg, generator=gens).images
    for r, im in zip(chunk, images):
        # 先写临时文件再改名：作业在写图时被抢占不会留下半张图（上面按“文件存在”跳过，坏图会一直被跳过）
        path = os.path.join(out_dir, f"{r['id']:05d}.png")
        im.save(path + ".tmp", format="PNG")
        os.replace(path + ".tmp", path)
    print(f"  {min(s + args.batch, len(todo))}/{len(todo)}", flush=True)
