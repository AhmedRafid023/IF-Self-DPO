"""给 generate.py 生成的图打 5 个分：PickScore / Aesthetics / CLIP(ViT-H-14) / HPSv2 / ImageReward。
打分器直接用官方仓库 utils/ 里的实现（来自 Diffusion-DPO），保证和论文同一套定义。

例: python scripts/score.py --prompts prompts/pickapic_val.jsonl --names base dpo sft selfdpo
输出: $PROJ/eval_scores/<dataset>/<name>.csv
"""
import argparse
import json
import os
import sys

import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # this repository
PROJ = os.environ.get("PROJ", ROOT)  # data, models and outputs (default: this repository)
REPO = ROOT  # utils/ (the scorers) sits next to train.py
ASSETS = os.path.join(PROJ, "assets")
SAVE_EVERY = 100
sys.path.insert(0, REPO)

p = argparse.ArgumentParser()
p.add_argument("--prompts", required=True)
p.add_argument("--names", nargs="+", required=True)
p.add_argument("--img_root", default=os.path.join(PROJ, "eval_images"))
p.add_argument("--out_root", default=os.path.join(PROJ, "eval_scores"))
args = p.parse_args()

dataset = os.path.splitext(os.path.basename(args.prompts))[0]
prompts = [json.loads(l) for l in open(args.prompts)]
os.makedirs(os.path.join(args.out_root, dataset), exist_ok=True)
device = "cuda"


def load_scorers():
    from utils import clip_utils, hps_utils, pickscore_utils
    hps_utils.root_path = ASSETS  # 原代码写死了 /export/share/bwallace/hps/
    cwd = os.getcwd()
    os.chdir(os.path.join(REPO, "utils"))  # aes_utils 用相对路径加载 aesthetics_model/*.pth
    from utils import aes_utils
    aes = aes_utils.Selector(device)
    os.chdir(cwd)
    import ImageReward as RM
    ir = RM.load(os.path.join(ASSETS, "ImageReward.pt"), device=device,
                 med_config=os.path.join(ASSETS, "med_config.json"))
    return {
        "pickscore": pickscore_utils.Selector(device).score,
        "aes": aes.score,
        "clip": clip_utils.Selector(device).score,
        "hps": hps_utils.Selector(device).score,
        "imagereward": lambda ims, prompt: [ir.score(prompt, ims[0])],  # 传单张图返回 float
    }


scorers = None
for name in args.names:
    out_csv = os.path.join(args.out_root, dataset, f"{name}.csv")
    img_dir = os.path.join(args.img_root, dataset, name)
    if os.path.exists(out_csv) and len(pd.read_csv(out_csv)) == len(prompts):
        print(f"skip {dataset}/{name} (already scored)")
        continue
    missing = [r["id"] for r in prompts if not os.path.exists(os.path.join(img_dir, f"{r['id']:05d}.png"))]
    if missing:
        print(f"skip {dataset}/{name}: {len(missing)} images missing")
        continue
    scorers = scorers or load_scorers()
    # 每 SAVE_EVERY 张存一次进度：preemptable 作业随时会被取消，HPDv2 在 V100 上要打一个多小时分
    part_csv = out_csv + ".part"
    rows, done = [], set()
    if os.path.exists(part_csv):
        rows = pd.read_csv(part_csv).to_dict("records")
        done = {r["id"] for r in rows}
        print(f"resuming {dataset}/{name}: {len(done)} already scored", flush=True)
    for r in tqdm(prompts, desc=f"{dataset}/{name}", mininterval=30):
        if r["id"] in done:
            continue
        im = Image.open(os.path.join(img_dir, f"{r['id']:05d}.png")).convert("RGB")
        row = dict(r)
        with torch.no_grad():
            for k, fn in scorers.items():
                row[k] = float(fn([im], r["prompt"])[0])
        rows.append(row)
        if len(rows) % SAVE_EVERY == 0:
            pd.DataFrame(rows).to_csv(part_csv + ".tmp", index=False)
            os.replace(part_csv + ".tmp", part_csv)
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    if os.path.exists(part_csv):
        os.remove(part_csv)
    print(f"wrote {out_csv}")
