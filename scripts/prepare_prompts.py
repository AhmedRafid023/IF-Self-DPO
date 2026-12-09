"""生成论文用的三个评测 prompt 集，写成 prompts/<name>.jsonl（每行 {"id", "prompt", "category"}）。

- pickapic_val: Pick-a-Pic v2 validation_unique，500 条
- pickapic_test: Pick-a-Pic v2 test_unique（2026-11-13 加）
- parti:        PartiPrompts，1632 条
- hpdv2:        HPDv2 benchmark (anime / concept-art / paintings / photo)，3200 条
"""
import csv
import glob
import json
import os

import pandas as pd
from huggingface_hub import hf_hub_download

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # this repository
PROJ = os.environ.get("PROJ", ROOT)  # data, models and outputs (default: this repository)
OUT = os.path.join(ROOT, "prompts")
os.makedirs(OUT, exist_ok=True)


def write(name, rows):
    with open(os.path.join(OUT, f"{name}.jsonl"), "w") as f:
        for i, (prompt, cat) in enumerate(rows):
            f.write(json.dumps({"id": i, "prompt": prompt, "category": cat}) + "\n")
    print(f"{name}: {len(rows)} prompts")


val = glob.glob(os.path.join(PROJ, "data/pickapic_v2/data/validation_unique-*.parquet"))
assert len(val) == 1, val
captions = pd.read_parquet(val[0], columns=["caption"])["caption"].tolist()
write("pickapic_val", [(c, "") for c in captions])

# 2026-11-13 加：提案要求在 Pick-a-Pic test 上评测；validation_unique 同时是 IF 影响力的目标集 T，在它上面评测会偏乐观
test = glob.glob(os.path.join(PROJ, "data/pickapic_v2/data/test_unique-*.parquet"))
assert len(test) == 1, test
write("pickapic_test", [(c, "") for c in pd.read_parquet(test[0], columns=["caption"])["caption"].tolist()])

tsv = hf_hub_download("nateraw/parti-prompts", "PartiPrompts.tsv", repo_type="dataset")
with open(tsv) as f:
    write("parti", [(r["Prompt"], r["Category"]) for r in csv.DictReader(f, delimiter="\t")])

rows = []
for cat in ["anime", "concept-art", "paintings", "photo"]:
    path = hf_hub_download("zhwang/HPDv2", f"benchmark/{cat}.json", repo_type="dataset")
    rows += [(p, cat) for p in json.load(open(path))]
write("hpdv2", rows)
