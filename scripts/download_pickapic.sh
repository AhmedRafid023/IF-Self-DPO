#!/bin/bash
# 从 liuhuohuo2/pick-a-pic-v2（原 yuvalkirstain/pickapic_v2 已下架，此为完整镜像）下载子集。
# 用法: bash scripts/download_pickapic.sh [训练分片数，默认全部 645]
# 训练分片按固定随机种子从 645 个里抽，保证可复现；可以重复运行，已下完的文件会跳过。
set -euo pipefail

N=${1:-645}   # all 645 training shards, as in the paper and our runs
REPO=liuhuohuo2/pick-a-pic-v2
ROOT=$(cd "$(dirname "$0")/.." && pwd)
OUT=${PROJ:-$ROOT}/data/pickapic_v2/data
mkdir -p "$OUT"

LIST=$OUT/../file_list.json
curl -sfL "https://huggingface.co/api/datasets/$REPO/tree/main/data" -o "$LIST"
FILES=$(python3 - "$N" "$LIST" <<'EOF'
import json, random, sys
files = sorted(f["path"] for f in json.load(open(sys.argv[2])) if f["type"] == "file")
train = [f for f in files if f.split("/")[-1].startswith("train-")]
keep = [f for f in files if f.split("/")[-1].startswith(("validation_unique-", "test_unique-"))]
random.Random(0).shuffle(train)
print("\n".join(keep + sorted(train[: int(sys.argv[1])])))
EOF
)

for f in $FILES; do
  dst="$OUT/$(basename "$f")"
  [ -f "$dst" ] && { echo "skip $f"; continue; }
  curl -sfL --retry 5 -C - -o "$dst.part" "https://huggingface.co/datasets/$REPO/resolve/main/$f" && mv "$dst.part" "$dst"
  echo "done $f"
done
echo "DOWNLOAD COMPLETE: $(ls "$OUT"/*.parquet | wc -l) files, $(du -sh "$OUT" | cut -f1)"
