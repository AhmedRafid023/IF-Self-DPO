"""Build IF-Self-DPO preference pairs by global rank, from ``influence.parquet`` and the shards.

Pairs are defined over the whole ranking (PLAN.md Section 3): ``x_(j)`` against ``x_(N+1-j)`` or
``x_(j+1)``, where the ranks are global. The two images of a pair usually sit in different
shards, and parquet cannot read a single row without reading its row group, so pairs are not
fetched one at a time. Instead, each epoch:

  1. Shards are split at random into groups of ``group_files``.
  2. Every pair belongs to the two groups holding its images (possibly the same group).
  3. Group A is loaded and kept in RAM as compressed JPEG bytes. Then, for each group B, only
     the rows paired with A are read, and those pairs are shuffled and yielded.

Every global pair is therefore yielded exactly once per epoch, with no copy of the dataset. RAM
per worker is about ``group_files * 300 MB``. Disk reads per epoch are about
``645 / (2 * group_files) + 1`` times the dataset, so a larger ``group_files`` trades RAM for I/O.
Order is shuffled within each pair of groups, not across the whole epoch.

[cap6614, 2026-11-05] Repeated rows. ``influence.parquet`` may hold every labelled training row
(851,293, made by ``scripts/expand_influence.py``) instead of one row per distinct (caption,
preferred image). Its ``unique_rank`` column then names each row's distinct image: copies share
it, carry the same score and sit next to each other in the ranking. A pair never compares an image
with itself, so pairs whose two rows share ``unique_rank`` are skipped (least, random), and
``second`` pairs each row with the next row holding a different image. Images are cached by
``unique_rank``, so each distinct image is read once per group however many copies it has.
Without that column every row is its own image and the behaviour is unchanged.

[cap6614, 2026-11-17] Subsets. ``keep`` trains on the top of the ranking only: "positive" keeps the
rows with score > 0 (predicted to lower the target loss), a fraction such as "0.5" keeps that share of
the rows, rounded. The ranking is cut before pairs are formed, so winners and losers both come from
the kept rows and the rules work on the shorter ranking as before. ``None`` keeps every row.

[cap6614, 2026-11-17] Rule "table". ``loser_table`` is an .npz with ``ids`` (unique_rank) and ``loser`` (the
unique_rank of that image's loser, -1 for none), e.g. the nearest DreamSim neighbour with a different prompt
(~/cap6614/scripts/dreamsim_table.py). Every kept row is a winner once per epoch against the first kept row
holding its image's loser. A row whose image has no loser, or whose loser is not among the kept rows, gets a
random other image, as in "random". ``tokenizer_2`` (SDXL's second tokenizer) adds ``input_ids_2``.

Batches use train.py's layout, so the training loop can consume them directly:
    pixel_values     (6, H, W): winner then loser on the channel axis, as train.py's DPO batch
    input_ids        the winner's caption (the prompt)
    loser_input_ids  the loser's caption (the control signal c^l for Ctrl-* configurations)
    score_gap        s_winner - s_loser, for logging
    winner_rank, loser_rank  global ranks, 1 = most influential
"""
from __future__ import annotations

import multiprocessing as mp
import os
import random
from io import BytesIO
from typing import Dict

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image

from influence.parquet_data import iter_winner_bytes, shard_paths

PAIR_RULES = ("least", "least_oneway", "second", "random", "table")


def keep_rows(score: np.ndarray, keep: str | None) -> int:
    """[cap6614, 2026-11-17] How many top-ranked rows to train on (see the module docstring)."""
    n = score.size
    if keep in (None, "", "all"):
        return n
    if np.any(np.diff(score) > 0):
        raise ValueError("influence.parquet must be sorted by descending score to keep its top")
    if keep == "positive":
        return int(np.count_nonzero(score > 0))
    fraction = float(keep)
    if not 0 < fraction <= 1:
        raise ValueError(f"keep must be 'positive' or a fraction in (0, 1], got {keep!r}")
    return int(round(fraction * n))


def pair_positions(n: int, rule: str, rng: np.random.Generator, image: np.ndarray | None = None,
                   table: np.ndarray | None = None) -> np.ndarray:
    """Return ``(winner, loser)`` positions into a list sorted by descending score.

    least   [cap6614, 2026-11-06] x_(j) and its mirror x_(n+1-j), in both directions: each
            sample wins once, under its own caption, against its mirror. So every sample is a
            winner once, as with second and random, and the rules differ only in the loser.
    least_oneway  the proposal's original: x_(j) vs x_(n+1-j) for the top half only, so the
            lower-scored half are only ever losers.
    second  x_(j) vs x_(j+1), without wrapping x_(n) around to x_(1).
    random  every sample wins once against a random other sample (Self-DPO baseline).

    ``image`` gives each position's distinct image (copies are contiguous). With it, no pair
    compares an image with itself: least and random drop or redraw such pairs, and second pairs
    x_(j) with the next position holding a different image.
    """
    if rule in ("least", "least_oneway"):
        winners = np.arange(n // 2)
        losers = n - 1 - winners
        if rule == "least":
            winners, losers = np.concatenate([winners, losers]), np.concatenate([losers, winners])
    elif rule == "second":
        winners = np.arange(max(n - 1, 0))
        losers = winners + 1
        if image is not None:
            run_start = np.flatnonzero(np.diff(image) != 0) + 1
            if np.unique(image).size != run_start.size + 1:
                raise ValueError("Copies of an image must be contiguous in the ranking")
            # Next position with a different image: the start of the next run
            losers = np.append(run_start, n)[np.searchsorted(run_start, winners, side="right")]
            winners = winners[losers < n]
            losers = losers[losers < n]
    elif rule == "random":
        winners = np.arange(n if n > 1 else 0)
        losers = rng.permutation(winners)
        clash = losers == winners
        losers[clash] = (losers[clash] + 1) % max(n, 1)
        if image is not None:
            clash = image[winners] == image[losers]
            while clash.any():
                losers[clash] = rng.integers(0, n, int(clash.sum()))
                clash = image[winners] == image[losers]
    elif rule == "table":
        # [cap6614, 2026-11-17] loser position of each position from a precomputed table; -1 = draw a random one
        winners = np.arange(n if n > 1 else 0)
        losers = np.asarray(table[:n], dtype=np.int64).copy()
        miss = losers < 0
        if miss.any():
            losers[miss] = rng.integers(0, n, int(miss.sum()))
            img = image if image is not None else np.arange(n)
            clash = img[winners] == img[losers]
            while clash.any():
                losers[clash] = rng.integers(0, n, int(clash.sum()))
                clash = img[winners] == img[losers]
    else:
        raise ValueError(f"Unknown pair rule {rule!r}; expected one of {PAIR_RULES}")
    if image is not None and rule not in ("random", "table"):
        keep = image[winners] != image[losers]
        winners, losers = winners[keep], losers[keep]
    return np.stack([winners, losers], axis=1)


class InfluencePairDataset(torch.utils.data.IterableDataset):
    """Stream every globally ranked pair once per epoch, reading the shards in place.

    Use the same ``seed`` for all configurations so they see pairs in the same order.
    ``transform`` should be train.py's ``train_transforms``. Pass ``proportion_empty_prompts=0``
    for Ctrl-* configurations, where an empty winner prompt would make the contrast meaningless.
    """

    def __init__(
        self,
        run_dir: str,
        tokenizer,
        transform,
        rule: str = "least",
        group_files: int = 32,
        seed: int = 0,
        proportion_empty_prompts: float = 0.2,
        data_dir: str | None = None,
        keep: str | None = None,
        loser_table: str | None = None,
        tokenizer_2=None,
    ):
        if rule not in PAIR_RULES:
            raise ValueError(f"Unknown pair rule {rule!r}; expected one of {PAIR_RULES}")
        self.tokenizer, self.transform, self.rule = tokenizer, transform, rule
        self.tokenizer_2 = tokenizer_2
        self.group_files, self.seed = group_files, seed
        self.proportion_empty_prompts = proportion_empty_prompts
        self.paths = shard_paths(run_dir, data_dir)
        # influence.parquet is in rank order, so position p here is rank p + 1. NumPy and Arrow
        # buffers are shared between forked workers rather than duplicated.
        table = pq.read_table(os.path.join(run_dir, "influence.parquet"))
        self.total_rows = table.num_rows
        table = table.slice(0, keep_rows(table["score"].to_numpy(), keep))  # [cap6614] top of the ranking only
        self.file_id = table["file_id"].to_numpy()
        self.row_idx = table["row_idx"].to_numpy()
        self.winner_col = table["winner_col"].to_numpy()
        self.score = table["score"].to_numpy()
        self.captions = table["caption"].combine_chunks()
        # Distinct image of each position (see the module docstring); every row is its own without repeats
        has_repeats = "unique_rank" in table.column_names
        self.image = table["unique_rank"].to_numpy() if has_repeats else np.arange(self.file_id.size)
        self._image_arg = self.image if has_repeats else None
        # [cap6614] rule "table": loser position of every kept position (-1 = random), see the module docstring
        self._table, self.table_missing = None, 0
        if rule == "table":
            if not loser_table:
                raise ValueError('rule "table" needs loser_table')
            t = np.load(loser_table)
            loser_of = np.full(int(max(self.image.max(), t["ids"].max())) + 1, -1, np.int64)
            loser_of[t["ids"]] = t["loser"]
            kept_images, first_pos = np.unique(self.image, return_index=True)
            want = loser_of[self.image]                       # loser image of each kept position
            k = np.searchsorted(kept_images, np.maximum(want, 0))
            found = (want >= 0) & (k < kept_images.size) & (kept_images[np.minimum(k, kept_images.size - 1)] == want)
            self._table = np.where(found, first_pos[np.minimum(k, kept_images.size - 1)], -1)
            self.table_missing = int((~found).sum())
        if rule in ("random", "table"):
            self._len = self.file_id.size if self.file_id.size > 1 else 0
        else:  # deterministic rules: count once
            self._len = len(pair_positions(self.file_id.size, rule, None, self._image_arg))
        self._epoch = mp.Value("i", 0)  # survives worker processes being re-created each epoch
        # [cap6614] (DataLoader iterator, workers of it that have finished): the last worker to finish
        # advances the epoch. Worker 0 used to, but when it finished first (as after skipping most of an
        # epoch) a worker that had not started yet read the next epoch and yielded its pairs instead.
        self._finished = mp.Array("q", 2)
        self._resume = None  # (epoch, batches, batch_size, drop_last), see skip_batches

    def __len__(self) -> int:
        return self._len

    def skip_batches(self, epoch: int, batches: int, batch_size: int, drop_last: bool = True) -> None:
        """[cap6614] On resume, start ``epoch`` after the first ``batches`` DataLoader batches.

        The order within an epoch depends only on (seed, epoch), so a resumed run would otherwise
        replay the start of the epoch. Call this before the DataLoader iterator is created, with the
        DataLoader's own ``batch_size`` and ``drop_last``. Skipped pairs are not read from disk, but
        their random draws are still made, so the remaining pairs come in the same order as in an
        uninterrupted epoch. Later epochs are unaffected.

        A fresh DataLoader iterator takes its first batch from worker 0, so on resume the workers swap
        roles: worker 0 does the share of the worker whose batch came next in the uninterrupted epoch.
        """
        self._resume = (epoch, batches, batch_size, drop_last) if batches > 0 else None

    def _resume_plan(self, num_workers: int, epoch: int, first_group: np.ndarray):
        """Return (offset, skip): worker w does the share of worker (w + offset) % num_workers of an
        uninterrupted epoch, and skip[r] of share r's pairs were consumed before the resume."""
        if self._resume is None or self._resume[0] != epoch:
            return 0, np.zeros(num_workers, dtype=np.int64)
        _, batches, batch_size, drop_last = self._resume
        # Each worker batches its own pairs; the DataLoader takes one batch from each worker in
        # turn, dropping workers that have run out.
        groups = np.unique(first_group)
        pairs_per_group = np.array([np.count_nonzero(first_group == g) for g in groups])
        per_worker = np.bincount(groups % num_workers, weights=pairs_per_group, minlength=num_workers).astype(np.int64)
        per_worker_batches = per_worker // batch_size if drop_last else -(-per_worker // batch_size)
        if batches >= per_worker_batches.sum():
            raise ValueError(f"Cannot skip {batches} batches: epoch {epoch} only has {per_worker_batches.sum()}")
        owner = np.concatenate([np.full(b, w) for w, b in enumerate(per_worker_batches)])
        turn = np.concatenate([np.arange(b) for b in per_worker_batches])
        order = np.lexsort((owner, turn))
        skip = np.bincount(owner[order[:batches]], minlength=num_workers) * batch_size
        return (int(owner[order[batches - 1]]) + 1) % num_workers, skip

    def _load_images(self, positions: np.ndarray) -> Dict[int, bytes]:
        """Read the preferred JPEG of each distinct image among the positions, one shard at a time."""
        _, first = np.unique(self.image[positions], return_index=True)
        positions = positions[first]  # one position per distinct image; copies point at the same row
        files = self.file_id[positions]
        images: Dict[int, bytes] = {}
        for file_id in np.unique(files):
            selected = positions[files == file_id]
            selected = selected[np.argsort(self.row_idx[selected])]
            for k, payload in iter_winner_bytes(
                self.paths[int(file_id)], self.row_idx[selected], self.winner_col[selected]
            ):
                images[int(self.image[selected[k]])] = payload
        return images

    def _tokenize(self, caption: str, tokenizer=None) -> torch.Tensor:
        tokenizer = tokenizer or self.tokenizer
        return tokenizer(
            caption,
            max_length=tokenizer.model_max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        ).input_ids[0]

    def _image(self, payload: bytes) -> torch.Tensor:
        return self.transform(Image.open(BytesIO(payload)).convert("RGB"))

    def _item(self, winner: int, loser: int, images, prompt_rng: random.Random) -> dict:
        winner_caption = self.captions[winner].as_py()
        prompt = "" if prompt_rng.random() < self.proportion_empty_prompts else winner_caption
        item = {
            "pixel_values": torch.cat([self._image(images(winner)), self._image(images(loser))], dim=0),
            "input_ids": self._tokenize(prompt),
            "loser_input_ids": self._tokenize(self.captions[loser].as_py()),
            "score_gap": float(self.score[winner] - self.score[loser]),
            "winner_rank": winner + 1,
            "loser_rank": loser + 1,
        }
        if self.tokenizer_2 is not None:  # [cap6614] SDXL's second text encoder
            item["input_ids_2"] = self._tokenize(prompt, self.tokenizer_2)
        return item

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        worker, num_workers = (info.id, info.num_workers) if info else (0, 1)
        epoch = self._epoch.value

        # Workers derive identical pairs and groups from the shared seed, then each takes the
        # groups it owns, so every pair is yielded by exactly one worker.
        shared = np.random.default_rng([self.seed, epoch])
        pairs = pair_positions(self.file_id.size, self.rule, shared, self._image_arg, self._table)
        shuffled_files = shared.permutation(np.unique(self.file_id))
        group_of_file = np.zeros(int(self.file_id.max()) + 1, dtype=np.int64)
        group_of_file[shuffled_files] = np.arange(shuffled_files.size) // self.group_files
        group_of_position = group_of_file[self.file_id]

        winner_group, loser_group = group_of_position[pairs[:, 0]], group_of_position[pairs[:, 1]]
        first_group = np.minimum(winner_group, loser_group)
        other_group = np.maximum(winner_group, loser_group)

        offset, skips = self._resume_plan(num_workers, epoch, first_group)
        share = (worker + offset) % num_workers  # this worker's share of the epoch; = worker unless resuming
        rng = np.random.default_rng([self.seed, epoch, share + 1])
        prompt_rng = random.Random(f"{self.seed}-{epoch}-{share}")
        skip = int(skips[share])

        for group in np.unique(first_group):
            if group % num_workers != share:
                continue
            group_pairs = pairs[first_group == group]
            group_others = other_group[first_group == group]
            others = rng.permutation(np.unique(group_others))
            if skip >= len(group_pairs):  # consumed before the resume: same draws, no reads
                for other in others:
                    rng.permutation(np.count_nonzero(group_others == other))
                for _ in range(len(group_pairs)):
                    prompt_rng.random()
                skip -= len(group_pairs)
                continue
            positions = group_pairs.ravel()
            cached = self._load_images(positions[group_of_position[positions] == group])

            for other in others:
                block = group_pairs[group_others == other]
                block = block[rng.permutation(len(block))]
                if skip:
                    done = min(skip, len(block))
                    for _ in range(done):
                        prompt_rng.random()
                    block, skip = block[done:], skip - done
                    if not len(block):
                        continue
                positions = block.ravel()
                loaded = {} if other == group else self._load_images(positions[group_of_position[positions] != group])

                def images(position: int) -> bytes:
                    image = int(self.image[position])
                    return cached[image] if image in cached else loaded[image]

                for winner, loser in block.tolist():
                    yield self._item(winner, loser, images, prompt_rng)
                del loaded
            del cached

        if info is None:  # a single process cannot race with itself
            last = True
        else:
            iterator = (info.seed - info.id) % (1 << 62)  # base_seed, drawn afresh for each DataLoader iterator
            with self._finished.get_lock():
                if self._finished[0] != iterator:
                    self._finished[0], self._finished[1] = iterator, 0
                self._finished[1] += 1
                last = self._finished[1] == num_workers
        if last:  # every worker of this iterator has read the epoch by now
            with self._epoch.get_lock():
                self._epoch.value = epoch + 1
