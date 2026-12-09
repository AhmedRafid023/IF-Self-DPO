"""把影响力排序从 237,530 个去重行展开回 851,293 行（方案 B，2026-11-05，见 REPRODUCTION.md）。

ra375875 的 manifest 去掉了重复的 (caption, preferred 图) 行，只给每组的第一行打了分。
重复行的图、caption、噪声都一样，分数也一样，所以直接沿用代表行的分数，不用重新打分。

输出 <out_dir>/influence.parquet，每个训练行（排除 split decision）一行，按分数从高到低排，同一组的重复行排在一起：
    file_id, row_idx, winner_col   代表行的位置：图和它完全一样，加载器只需读一份
    caption                        这一行自己的 caption（和代表行最多差大小写、空格）
    score, influence               沿用代表行
    rank                           1..N，1 = 影响最大
    unique_rank                    代表行在原排序里的名次（1..237,530），同组的行相同；加载器靠它跳过“自己对自己”
    src_file_id, src_row_idx       这一行自己在 shard 里的位置
其余文件（files.json、manifest.parquet、state.pt、influence_summary.json）原样拷过去，code/ 用改过的加载器。
只用 pyarrow / numpy，登录节点上可以跑（约 10 分钟）:
    python scripts/expand_influence.py outputs/influence_sd15_tuned outputs/influence_sd15_tuned_851k
"""
import hashlib
import json
import os
import shutil
import sys
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

src_dir, out_dir = sys.argv[1], sys.argv[2]
pa.set_cpu_count(1)
pa.set_io_thread_count(1)


# 和 code/influence/parquet_data.py 里的去重键完全一致（那边会 import torch，登录节点上不能导入）
def _hash64(strings):
    return np.fromiter(
        (int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "little") for s in strings),
        dtype=np.uint64,
        count=len(strings),
    )


def _normalize_caption(caption):
    return " ".join(caption.lower().split())


with open(os.path.join(src_dir, "files.json")) as f:
    info = json.load(f)
assert info["split"] == "train", info["split"]

t0 = time.time()
file_ids, row_ids, winner_cols, captions, keys = [], [], [], [], []
# files.json 也列了目标集（validation_unique）的 shard，排在训练 shard 后面；只展开训练 shard
train_files = [e for e in info["files"] if e["name"].startswith(f"{info['split']}-")]
assert info["files"][:len(train_files)] == train_files, "train shards must come first in files.json"
for file_id, entry in enumerate(train_files):
    path = os.path.join(info["data_dir"], entry["name"])
    assert os.path.getsize(path) == entry["size"], f"{path} changed since the manifest was built"
    table = pq.ParquetFile(path).read(columns=["label_0", "caption", "image_0_uid", "image_1_uid"], use_threads=False)
    labels = table.column("label_0").to_numpy()
    rows = np.flatnonzero((labels == 0) | (labels == 1))
    winner = (labels[rows] == 0).astype(np.int8)  # 0 -> jpg_0 preferred, 1 -> jpg_1 preferred
    caps = table.column("caption").take(pa.array(rows)).to_pylist()
    uid_0 = table.column("image_0_uid").take(pa.array(rows)).to_pylist()
    uid_1 = table.column("image_1_uid").take(pa.array(rows)).to_pylist()
    file_ids.append(np.full(rows.size, file_id, dtype=np.int32))
    row_ids.append(rows.astype(np.int32))
    winner_cols.append(winner)
    captions.extend(caps)
    keys.extend(f"False\0{_normalize_caption(c)}\0{u1 if w else u0}" for c, u0, u1, w in zip(caps, uid_0, uid_1, winner))
    if file_id % 50 == 0:
        print(f"shard {file_id}/{len(train_files)}, {len(captions)} rows, {time.time() - t0:.0f}s", flush=True)

file_id = np.concatenate(file_ids)
row_idx = np.concatenate(row_ids)
winner_col = np.concatenate(winner_cols)
n = file_id.size
_, first, group = np.unique(_hash64(keys), return_index=True, return_inverse=True)
del keys
print(f"{n} labelled rows, {first.size} distinct (caption, preferred image)", flush=True)

# 代表行（每组第一次出现的行）就是原排序里打过分的行：逐一对上
ranked = pq.read_table(os.path.join(src_dir, "influence.parquet"))
r_file, r_row = ranked["file_id"].to_numpy(), ranked["row_idx"].to_numpy()
r_rank = ranked["rank"].to_numpy()
assert first.size == ranked.num_rows, (first.size, ranked.num_rows)
loc = lambda f, r: f.astype(np.int64) * 1_000_000 + r
rep_loc = loc(file_id[first], row_idx[first])
order = np.argsort(loc(r_file, r_row))
pos = np.searchsorted(loc(r_file, r_row)[order], rep_loc)
assert np.array_equal(loc(r_file, r_row)[order][pos], rep_loc), "representative rows do not match influence.parquet"
rep_to_ranked = order[pos]  # 第 g 组 -> influence.parquet 里的行号
assert np.array_equal(winner_col[first], ranked["winner_col"].to_numpy()[rep_to_ranked])

row_ranked = rep_to_ranked[group]  # 每一行 -> 它的代表行在 influence.parquet 里的行号
unique_rank = r_rank[row_ranked]
# 按代表行名次排，同组内按自己的位置排，这样重复行连在一起
sort = np.lexsort((row_idx, file_id, unique_rank))
row_ranked, unique_rank = row_ranked[sort], unique_rank[sort]
table = pa.table({
    "file_id": r_file[row_ranked],
    "row_idx": r_row[row_ranked],
    "winner_col": ranked["winner_col"].to_numpy()[row_ranked],
    "caption": pa.array([captions[i] for i in sort], type=pa.large_string()),
    "score": ranked["score"].to_numpy()[row_ranked],
    "influence": ranked["influence"].to_numpy()[row_ranked],
    "rank": np.arange(1, n + 1, dtype=np.int64),
    "unique_rank": unique_rank,
    "src_file_id": file_id[sort],
    "src_row_idx": row_idx[sort],
})
assert np.all(np.diff(table["score"].to_numpy()) <= 0), "scores must be non-increasing"

os.makedirs(out_dir)  # 已存在就报错，不覆盖
for name in ("files.json", "manifest.parquet", "state.pt", "influence_summary.json"):
    shutil.copy2(os.path.join(src_dir, name), out_dir)
pq.write_table(table, os.path.join(out_dir, "influence.parquet"))
counts = np.bincount(group)
sample = np.arange(0, n, max(1, n // 20000))  # 抽样约 2 万行，估计自己的 caption 和代表行不一样（只差大小写、空格）的比例
rep_captions = ranked["caption"].take(pa.array(row_ranked[sample])).to_pylist()
own_captions = table["caption"].take(pa.array(sample)).to_pylist()
summary = {
    "source_run_dir": os.path.abspath(src_dir),
    "rows": int(n),
    "distinct": int(first.size),
    "repeats": int(n - first.size),
    "copies_per_distinct_mean": float(counts.mean()),
    "copies_per_distinct_percentiles_50_90_99_max": [int(np.percentile(counts, q)) for q in (50, 90, 99)] + [int(counts.max())],
    "distinct_with_repeats": int((counts > 1).sum()),
    "caption_differs_from_representative_sampled": [int(sum(a != b for a, b in zip(rep_captions, own_captions))), int(sample.size)],
}
with open(os.path.join(out_dir, "expand_summary.json"), "w") as f:
    json.dump(summary, f, indent=1)
print(json.dumps(summary, indent=1))
print(f"wrote {out_dir} in {time.time() - t0:.0f}s")
