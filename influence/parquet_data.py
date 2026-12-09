"""Read Pick-a-Pic directly from its parquet shards. Nothing is copied or cached.

``datasets.load_dataset`` converts parquet into an Arrow cache, which for this dataset is a
second ~300 GB on disk. This module goes through pyarrow instead, so the shards are the only
copy and can stay read-only. A row is addressed by ``(file_id, row_idx)``.

Memory stays bounded because:
  * column projection means the manifest never touches image bytes;
  * images are read in small record batches, and only the rows that are needed get copied
    into Python;
  * decoding runs in threads, not worker processes, so the parquet buffers are not duplicated.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import queue
import threading
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from io import BytesIO
from typing import Iterator, List, Sequence, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from PIL import Image
from torchvision import transforms

IMAGE_COLUMNS = ("jpg_0", "jpg_1")
UID_COLUMNS = ("image_0_uid", "image_1_uid")

SPLIT_TRAIN, SPLIT_TARGET = 0, 1
SPLIT_NAMES = {SPLIT_TRAIN: "train", SPLIT_TARGET: "target"}


def _hash64(strings: Sequence[str]) -> np.ndarray:
    return np.fromiter(
        (int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "little") for s in strings),
        dtype=np.uint64,
        count=len(strings),
    )


def _normalize_caption(caption: str) -> str:
    return " ".join(caption.lower().split())


def build_manifest(
    data_dir: str,
    run_dir: str,
    split: str = "train",
    target_split: str = "validation_unique",
    seed: int = 0,
    limit_train_rows: int = 0,
) -> dict:
    """Index the training and target rows into ``manifest.parquet`` without reading image bytes.

    Each row keeps its preferred image and caption. As in train.py, split decisions
    (``label_0`` not in {0, 1}) are dropped, and the preferred image is ``jpg_0`` when
    ``label_0 == 1``.

    Repeated (caption, preferred image) rows within a split are dropped. They would get identical
    scores, so they would sit next to each other in the ranking and a second-most pair would
    compare an image with itself.

    The target set is the dataset's own ``target_split``, so nothing is held out of training: a
    training row stays even if a target row shares its caption. The summary reports that overlap.

    ``limit_train_rows`` is for test runs only: it keeps that many training rows, taken from two
    random shards so that a two-GPU split can be tested. Ranks from such a run mean nothing.
    """
    train_paths = sorted(glob.glob(os.path.join(data_dir, f"{split}-*.parquet")))
    target_paths = sorted(glob.glob(os.path.join(data_dir, f"{target_split}-*.parquet")))
    for name, found in ((split, train_paths), (target_split, target_paths)):
        if not found:
            raise FileNotFoundError(f"No {name}-*.parquet files in {data_dir}")
    paths = train_paths + target_paths
    num_train_files = len(train_paths)

    schema_names = set(pq.read_schema(train_paths[0]).names) & set(pq.read_schema(target_paths[0]).names)
    missing = {"label_0", "caption", *IMAGE_COLUMNS} - schema_names
    if missing:
        raise ValueError(f"{split} and {target_split} lack columns {sorted(missing)}; shared: {sorted(schema_names)}")
    has_uids = set(UID_COLUMNS) <= schema_names
    if not has_uids:
        print(f"WARNING: no {UID_COLUMNS} columns, so repeated images cannot be removed.", flush=True)
    columns = ["label_0", "caption"] + (list(UID_COLUMNS) if has_uids else [])

    file_ids: List[np.ndarray] = []
    row_ids: List[np.ndarray] = []
    winner_cols: List[np.ndarray] = []
    captions: List[str] = []
    dedup_keys: List[str] = []
    file_info = []
    for file_id, path in enumerate(paths):
        table = pq.ParquetFile(path).read(columns=columns, use_threads=False)
        labels = table.column("label_0").to_numpy()
        rows = np.flatnonzero((labels == 0) | (labels == 1))
        winner = (labels[rows] == 0).astype(np.int8)  # 0 -> jpg_0 preferred, 1 -> jpg_1 preferred
        file_ids.append(np.full(rows.size, file_id, dtype=np.int32))
        row_ids.append(rows.astype(np.int32))
        winner_cols.append(winner)
        file_captions = table.column("caption").take(pa.array(rows)).to_pylist()
        captions.extend(file_captions)
        if has_uids:
            uid_0 = table.column(UID_COLUMNS[0]).take(pa.array(rows)).to_pylist()
            uid_1 = table.column(UID_COLUMNS[1]).take(pa.array(rows)).to_pylist()
            dedup_keys.extend(
                f"{file_id >= num_train_files}\0{_normalize_caption(c)}\0{u1 if w else u0}"
                for c, u0, u1, w in zip(file_captions, uid_0, uid_1, winner)
            )
        file_info.append({"name": os.path.basename(path), "num_rows": table.num_rows, "size": os.path.getsize(path)})
        del table
        pa.default_memory_pool().release_unused()

    file_id = np.concatenate(file_ids)
    row_idx = np.concatenate(row_ids)
    winner_col = np.concatenate(winner_cols)
    n_labelled = int((file_id < num_train_files).sum())

    # Keep the first occurrence of each (caption, preferred image) within a split.
    if has_uids:
        _, first = np.unique(_hash64(dedup_keys), return_index=True)
        keep = np.sort(first)
        file_id, row_idx, winner_col = file_id[keep], row_idx[keep], winner_col[keep]
        captions = [captions[i] for i in keep]
    del dedup_keys

    split_code = np.where(file_id < num_train_files, SPLIT_TRAIN, SPLIT_TARGET).astype(np.int8)
    n_unique = int((split_code == SPLIT_TRAIN).sum())
    if n_unique == 0 or n_unique == split_code.size:
        raise ValueError(f"{n_unique} {split} rows and {split_code.size - n_unique} {target_split} rows are usable.")

    caption_hash = _hash64([_normalize_caption(c) for c in captions])
    train_hash = caption_hash[split_code == SPLIT_TRAIN]
    target_hash = caption_hash[split_code == SPLIT_TARGET]
    caption_overlap = {
        "target_rows_with_train_caption": int(np.isin(target_hash, train_hash).sum()),
        "train_rows_with_target_caption": int(np.isin(train_hash, target_hash).sum()),
    }

    if limit_train_rows:
        rng = np.random.default_rng(seed)
        train = np.flatnonzero(split_code == SPLIT_TRAIN)
        per_shard = np.bincount(file_id[train], minlength=num_train_files)
        half = limit_train_rows - limit_train_rows // 2
        shards = rng.permutation(np.flatnonzero(per_shard >= half))[:2]
        if shards.size < 2:
            raise ValueError(f"Fewer than two shards hold {half} training rows. Lower --limit_train_rows.")
        keep = split_code != SPLIT_TRAIN
        keep[train[file_id[train] == shards[0]][:half]] = True
        keep[train[file_id[train] == shards[1]][: limit_train_rows // 2]] = True
        file_id, row_idx, winner_col, split_code = file_id[keep], row_idx[keep], winner_col[keep], split_code[keep]
        captions = [captions[i] for i in np.flatnonzero(keep)]

    os.makedirs(run_dir, exist_ok=True)
    manifest = pa.table(
        {
            "file_id": file_id,
            "row_idx": row_idx,
            "winner_col": winner_col,
            "split": split_code,
            "caption": pa.array(captions, type=pa.large_string()),
        }
    )
    pq.write_table(manifest, os.path.join(run_dir, "manifest.parquet.tmp"))
    os.replace(os.path.join(run_dir, "manifest.parquet.tmp"), os.path.join(run_dir, "manifest.parquet"))
    with open(os.path.join(run_dir, "files.json"), "w") as f:
        json.dump(
            {"data_dir": os.path.abspath(data_dir), "split": split, "target_split": target_split, "files": file_info},
            f,
            indent=1,
        )

    total_rows = sum(entry["num_rows"] for entry in file_info[:num_train_files])
    summary = {
        "files": num_train_files,
        "total_rows": total_rows,
        "split_decisions_removed": total_rows - n_labelled,
        "duplicates_removed": n_labelled - n_unique,
        **{name: int((split_code == code).sum()) for code, name in SPLIT_NAMES.items()},
        **caption_overlap,
    }
    return summary


class Manifest:
    """``manifest.parquet`` plus the shard paths it refers to."""

    def __init__(self, run_dir: str, data_dir: str | None = None):
        table = pq.read_table(os.path.join(run_dir, "manifest.parquet"))
        self.file_id = table.column("file_id").to_numpy()
        self.row_idx = table.column("row_idx").to_numpy()
        self.winner_col = table.column("winner_col").to_numpy()
        self.split = table.column("split").to_numpy()
        self.captions = table.column("caption")
        self.paths = shard_paths(run_dir, data_dir)

    def work_items(self, mask: np.ndarray) -> Iterator[Tuple[int, np.ndarray, np.ndarray, List[str]]]:
        """Yield ``(file_id, rows, winner_cols, captions)`` per shard, rows ascending."""
        selected = np.flatnonzero(mask)
        for fid in np.unique(self.file_id[selected]):
            sel = selected[self.file_id[selected] == fid]
            yield int(fid), self.row_idx[sel], self.winner_col[sel], self.captions.take(pa.array(sel)).to_pylist()


def shard_paths(run_dir: str, data_dir: str | None = None) -> List[str]:
    """Resolve shard paths, refusing shards that changed since the manifest was built."""
    with open(os.path.join(run_dir, "files.json")) as f:
        info = json.load(f)
    data_dir = data_dir or info["data_dir"]
    paths = []
    for entry in info["files"]:
        path = os.path.join(data_dir, entry["name"])
        if os.path.getsize(path) != entry["size"]:
            raise ValueError(f"{path} changed since the manifest was built; row indices would be wrong.")
        paths.append(path)
    return paths


def iter_winner_bytes(
    path: str, rows: np.ndarray, winner_cols: np.ndarray, read_batch: int = 32
) -> Iterator[Tuple[int, bytes]]:
    """Yield ``(position_in_rows, jpeg_bytes)`` for ascending ``rows`` of one shard.

    Row groups with no selected row are skipped entirely. Only selected values are copied into
    Python; each record batch's buffers are dropped once it has been consumed.
    """
    pf = pq.ParquetFile(path, memory_map=False, pre_buffer=False, buffer_size=1 << 20)
    try:
        group_start = 0
        for group in range(pf.num_row_groups):
            group_end = group_start + pf.metadata.row_group(group).num_rows
            lo, hi = np.searchsorted(rows, [group_start, group_end])
            if hi > lo:
                needed = sorted({IMAGE_COLUMNS[c] for c in winner_cols[lo:hi]})
                offset = group_start
                for batch in pf.iter_batches(
                    batch_size=read_batch, row_groups=[group], columns=needed, use_threads=False
                ):
                    columns = {name: batch.column(i) for i, name in enumerate(batch.schema.names)}
                    a, b = np.searchsorted(rows, [offset, offset + batch.num_rows])
                    for k in range(a, b):
                        yield int(k), columns[IMAGE_COLUMNS[winner_cols[k]]][int(rows[k]) - offset].as_py()
                    offset += batch.num_rows
                    if b >= hi:
                        break
            group_start = group_end
    finally:
        pf.close()
        pa.default_memory_pool().release_unused()


def scoring_transform(resolution: int):
    """train.py's transform without random flip, so a sample's score is deterministic."""
    return transforms.Compose(
        [
            transforms.Resize(resolution, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.CenterCrop(resolution),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ]
    )


def _decode(transform, payload: bytes):
    try:
        return transform(Image.open(BytesIO(payload)).convert("RGB"))
    except OSError:  # corrupt image: the row stays NaN and is excluded at merge
        return None


def stream_batches(
    path: str,
    rows: np.ndarray,
    winner_cols: np.ndarray,
    captions: List[str],
    batch_size: int,
    transform,
    pool: ThreadPoolExecutor,
) -> Iterator[Tuple[np.ndarray, torch.Tensor, List[str]]]:
    """Yield ``(positions, pixel_values, captions)`` for one shard."""
    decode = partial(_decode, transform)

    def build(positions: List[int], payloads: List[bytes]):
        images = list(pool.map(decode, payloads))
        kept = [i for i, image in enumerate(images) if image is not None]
        if not kept:
            return None
        return (
            np.asarray([positions[i] for i in kept]),
            torch.stack([images[i] for i in kept]),
            [captions[positions[i]] for i in kept],
        )

    positions: List[int] = []
    payloads: List[bytes] = []
    for position, payload in iter_winner_bytes(path, rows, winner_cols):
        positions.append(position)
        payloads.append(payload)
        if len(positions) == batch_size:
            built = build(positions, payloads)
            if built is not None:
                yield built
            positions, payloads = [], []
    if positions:
        built = build(positions, payloads)
        if built is not None:
            yield built


def prefetch(iterator, size: int = 2):
    """Run an iterator in a background thread with a bounded queue, which caps queued RAM."""
    items: queue.Queue = queue.Queue(maxsize=size)
    end = object()

    def run():
        try:
            for item in iterator:
                items.put(item)
            items.put(end)
        except BaseException as exc:  # re-raised in the consumer
            items.put(exc)

    threading.Thread(target=run, daemon=True).start()
    while True:
        item = items.get()
        if item is end:
            return
        if isinstance(item, BaseException):
            raise item
        yield item
