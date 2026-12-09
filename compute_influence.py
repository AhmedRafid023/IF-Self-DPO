#!/usr/bin/env python
"""Score Pick-a-Pic with DataInf and rank it for IF-Self-DPO, without copying the dataset.

Stages (launchers/influence_newton.sh submits them as Slurm jobs):

  manifest  Index the training rows and the target rows. CPU only, reads no image bytes.
  prepare   Compute the target gradient v, lambda and the hvp; save state.pt. One GPU.
  score     s_i for every training row, one result file per shard. Array job, resumable.
  merge     Collect the scores and rank them into influence.parquet.

Everything is written to --run_dir; the data directory is only read. Result: influence.parquet,
holding (file_id, row_idx, winner_col, caption, score, influence, rank) with no image bytes.
influence/pairs.py uses it to build pairs from the original shards.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import resource
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from influence.datainf import PerSampleLoRAGrads, StreamingDataInf, benefit_scores, fresh_lora, load_lora
from influence.parquet_data import (
    SPLIT_TARGET,
    SPLIT_TRAIN,
    Manifest,
    build_manifest,
    prefetch,
    scoring_transform,
    stream_batches,
)

DATAINF_TIMESTEPS = "25,225,425,525,725,925"  # the set used in DataInf's diffusion notebook


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def peak_ram_gb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # bytes on macOS, KiB on Linux
    return peak / 2**30 if sys.platform == "darwin" else peak / 2**20


class Models:
    """Frozen SD components, loaded exactly as in train.py and kept in float32 for gradients.

    With ``config["sdxl"]`` this follows train.py's ``--sdxl`` path: two text encoders whose
    penultimate hidden states are concatenated, the second encoder's pooled output as
    ``text_embeds``, ``time_ids = (res, res, 0, 0, res, res)``, and the VAE given by
    ``config["vae"]`` (train.py's ``--pretrained_vae_model_name_or_path``).
    """

    def __init__(self, config: dict, device: torch.device, gradient_checkpointing: bool = False):
        from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
        from transformers import CLIPTextModel, CLIPTokenizer

        model = config["pretrained_model_name_or_path"]
        self.device = device
        self.sdxl = bool(config.get("sdxl"))
        self.resolution = config["resolution"]
        self.scheduler = DDPMScheduler.from_pretrained(model, subfolder="scheduler")
        if self.scheduler.config.prediction_type != "epsilon":
            raise ValueError("Only epsilon prediction is supported, as in train.py.")
        self.tokenizers = [CLIPTokenizer.from_pretrained(model, subfolder="tokenizer")]
        self.text_encoders = [CLIPTextModel.from_pretrained(model, subfolder="text_encoder")]
        if self.sdxl:
            from transformers import CLIPTextModelWithProjection

            self.tokenizers.append(CLIPTokenizer.from_pretrained(model, subfolder="tokenizer_2"))
            self.text_encoders.append(CLIPTextModelWithProjection.from_pretrained(model, subfolder="text_encoder_2"))
        self.text_encoders = [encoder.to(device).eval() for encoder in self.text_encoders]
        vae = config.get("vae") or ""
        self.vae = AutoencoderKL.from_pretrained(vae or model, subfolder=None if vae else "vae").to(device).eval()
        self.unet = UNet2DConditionModel.from_pretrained(config["unet_init"] or model, subfolder="unet").to(device)
        for module in (*self.text_encoders, self.vae, self.unet):
            module.requires_grad_(False)
        if gradient_checkpointing:
            # diffusers only checkpoints in training mode. The UNet has no dropout or batch
            # statistics, so this changes memory use, not outputs.
            self.unet.enable_gradient_checkpointing()
            self.unet.train()
        else:
            self.unet.eval()
        self.latent_size = config["resolution"] // 2 ** (len(self.vae.config.block_out_channels) - 1)

    def _tokenize(self, tokenizer, captions):
        return tokenizer(
            captions,
            max_length=tokenizer.model_max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        ).input_ids.to(self.device)

    @torch.no_grad()
    def encode(self, pixels: torch.Tensor, captions):
        """Return ``(latents, encoder_hidden_states, added_cond_kwargs or None)``."""
        # The posterior mean rather than a sample, so a sample's score is reproducible.
        latents = self.vae.encode(pixels.to(self.device)).latent_dist.mean * self.vae.config.scaling_factor
        if not self.sdxl:
            return latents, self.text_encoders[0](self._tokenize(self.tokenizers[0], captions))[0], None
        hidden = []
        for tokenizer, encoder in zip(self.tokenizers, self.text_encoders):
            output = encoder(self._tokenize(tokenizer, captions), output_hidden_states=True)
            pooled = output[0]  # the last encoder's projected pooled output, as in train.py
            hidden.append(output.hidden_states[-2])
        res = self.resolution
        time_ids = torch.tensor([res, res, 0, 0, res, res], dtype=latents.dtype, device=self.device)
        added = {"text_embeds": pooled, "time_ids": time_ids.repeat(latents.shape[0], 1)}
        return latents, torch.cat(hidden, dim=-1), added


class Progress:
    """Log rows/s about every ``every`` seconds, for stages that take hours."""

    def __init__(self, label: str, total: int, every: float = 600.0):
        self.label, self.total, self.every = label, total, every
        self.done, self.started = 0, time.time()
        self.last = self.started

    def update(self, rows: int) -> None:
        self.done += rows
        now = time.time()
        if now - self.last >= self.every:
            self.last = now
            rate = self.done / (now - self.started)
            log(f"{self.label}: {self.done}/{self.total} rows, {rate:.2f} rows/s, "
                f"ETA {(self.total - self.done) / rate / 3600:.1f} h | {gpu_summary()}")


def gpu_summary() -> str:
    gpu = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0
    return f"peak RAM {peak_ram_gb():.2f} GB, peak GPU {gpu:.1f} GB"


def set_precision(config: dict) -> None:
    # TF32 matmuls are several times faster than full float32 on H100s. Off unless chosen, so
    # earlier runs (which did not record this setting) keep their numerics.
    torch.backends.cuda.matmul.allow_tf32 = bool(config.get("tf32"))


def iter_grads(manifest, mask, models, grad_fn, config, batch_size, num_workers, label):
    """Yield ``(positions, grads)`` over the selected rows, one shard at a time."""
    transform = scoring_transform(config["resolution"])
    progress = Progress(label, int(mask.sum()))
    with ThreadPoolExecutor(num_workers) as pool:
        for file_id, rows, cols, captions in manifest.work_items(mask):
            stream = stream_batches(manifest.paths[file_id], rows, cols, captions, batch_size, transform, pool)
            for positions, pixels, batch_captions in prefetch(stream):
                yield positions, grad_fn(*models.encode(pixels, batch_captions))
                progress.update(len(positions))


def cmd_manifest(args) -> None:
    # A new manifest would silently pair with the old state.pt, whose target and curvature differ.
    if os.path.exists(os.path.join(args.run_dir, "state.pt")) or glob.glob(os.path.join(args.run_dir, "scores", "*.npz")):
        sys.exit(f"{args.run_dir} already has results from an earlier manifest. Use a new --run_dir or delete it.")
    summary = build_manifest(args.data_dir, args.run_dir, args.split, args.target_split, args.seed, args.limit_train_rows)
    log(f"manifest: {json.dumps(summary)} | peak RAM {peak_ram_gb():.2f} GB")


def cmd_prepare(args) -> None:
    if glob.glob(os.path.join(args.run_dir, "scores", "*.npz")):
        sys.exit(f"{args.run_dir}/scores already has results from the current state.pt. Use a new --run_dir.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = {
        key: getattr(args, key)
        for key in (
            "pretrained_model_name_or_path", "unet_init", "lora_weights", "rank", "layers", "aggregate",
            "resolution", "seed", "lambda_const", "curvature_samples", "curvature_files", "lambda_samples",
            "sdxl", "vae", "tf32",
        )
    }
    if config["resolution"] is None:
        config["resolution"] = 1024 if args.sdxl else 512  # train.py's default
    config["timesteps"] = [int(t) for t in args.timesteps.split(",")]
    set_precision(config)

    models = Models(config, device, args.gradient_checkpointing)
    lora = load_lora(args.lora_weights, models.unet) if args.lora_weights else fresh_lora(
        models.unet, args.rank, args.seed, args.layers
    )
    generator = torch.Generator().manual_seed(args.seed)
    timesteps = torch.tensor(config["timesteps"], dtype=torch.long)
    noise = torch.randn(timesteps.numel(), 4, models.latent_size, models.latent_size, generator=generator)
    grad_fn = PerSampleLoRAGrads(
        models.unet, models.scheduler, lora, noise.to(device), timesteps.to(device), args.aggregate, args.unet_chunk
    )
    log(f"{'SDXL' if args.sdxl else 'SD1.5'} at {config['resolution']} px, UNet from {config['unet_init'] or 'the base model'}, "
        f"{len(lora)} LoRA layers, tf32={args.tf32}, unet_chunk={args.unet_chunk}, checkpointing={args.gradient_checkpointing}")

    manifest = Manifest(args.run_dir, args.data_dir)
    estimator = StreamingDataInf(args.lambda_const)

    target_mask = manifest.split == SPLIT_TARGET
    log(f"target gradient over {int(target_mask.sum())} rows")
    for _, grads in iter_grads(
        manifest, target_mask, models, grad_fn, config, args.batch_size, args.num_workers, "target"
    ):
        estimator.update_target(grads)
    estimator.finalize_target()

    # Curvature comes from random rows of a few random shards, so this does not scan the dataset.
    rng = np.random.default_rng(args.seed + 1)
    train = np.flatnonzero(manifest.split == SPLIT_TRAIN)
    files = rng.permutation(np.unique(manifest.file_id[train]))[: args.curvature_files]
    candidates = train[np.isin(manifest.file_id[train], files)]
    chosen = rng.choice(candidates, size=min(args.curvature_samples, candidates.size), replace=False)
    curvature_mask = np.zeros(manifest.split.size, dtype=bool)
    curvature_mask[chosen] = True
    # lambda must be known before the hvp sum starts, so the first rows only estimate lambda.
    num_lambda = max(1, min(args.lambda_samples, chosen.size // 4))
    log(f"curvature over {chosen.size} rows from {files.size} shards ({num_lambda} of them estimate lambda)")
    for _, grads in iter_grads(
        manifest, curvature_mask, models, grad_fn, config, args.batch_size, args.num_workers, "curvature"
    ):
        if estimator.num_lambda < num_lambda:
            estimator.update_lambda(grads)
            if estimator.num_lambda >= num_lambda:
                estimator.finalize_lambda()
        else:
            estimator.update_curvature(grads)
    if estimator.num_curvature == 0:
        sys.exit("No rows were left for the curvature term. Increase --curvature_samples.")

    hvp = estimator.hvp()
    path = os.path.join(args.run_dir, "state.pt")
    torch.save(
        {
            "config": config,
            "lora": lora,
            "noise": noise,
            "timesteps": timesteps,
            "hvp": {name: value.cpu() for name, value in hvp.items()},
            "lam": {name: value.cpu() for name, value in estimator.lam.items()},
            "num_target": estimator.num_target,
            "num_curvature": estimator.num_curvature,
        },
        path + ".tmp",
    )
    os.replace(path + ".tmp", path)
    num_params = sum(value.numel() for value in hvp.values())
    log(f"saved {path}: {len(hvp)} weight tensors, {num_params:,} gradient dims | {gpu_summary()}")


def cmd_score(args) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(os.path.join(args.run_dir, "state.pt"), map_location="cpu")
    config = state["config"]
    set_precision(config)
    models = Models(config, device, args.gradient_checkpointing)
    grad_fn = PerSampleLoRAGrads(
        models.unet,
        models.scheduler,
        state["lora"],
        state["noise"].to(device),
        state["timesteps"].to(device),
        config["aggregate"],
        args.unet_chunk,
    )
    hvp = {name: value.to(device) for name, value in state["hvp"].items()}

    manifest = Manifest(args.run_dir, args.data_dir)
    train_mask = manifest.split == SPLIT_TRAIN
    all_files = np.unique(manifest.file_id[train_mask])
    my_files = all_files[args.task_id :: args.num_tasks]
    out_dir = os.path.join(args.run_dir, "scores")
    os.makedirs(out_dir, exist_ok=True)
    todo = [f for f in my_files if not os.path.exists(os.path.join(out_dir, f"file_{f:05d}.npz"))]
    if args.limit_files:
        todo = todo[: args.limit_files]
    log(f"task {args.task_id}/{args.num_tasks}: {len(my_files)} shards assigned, {len(todo)} left")

    transform = scoring_transform(config["resolution"])
    started, done_rows = time.time(), 0
    with ThreadPoolExecutor(args.num_workers) as pool:
        for count, file_id in enumerate(todo, 1):
            file_mask = train_mask & (manifest.file_id == file_id)
            (_, rows, cols, captions), = manifest.work_items(file_mask)
            scores = np.full(rows.size, np.nan, dtype=np.float64)
            stream = stream_batches(manifest.paths[file_id], rows, cols, captions, args.batch_size, transform, pool)
            for positions, pixels, batch_captions in prefetch(stream):
                scores[positions] = benefit_scores(grad_fn(*models.encode(pixels, batch_captions)), hvp).cpu().numpy()

            # Written atomically: a requeued task redoes at most the shard it was working on.
            path = os.path.join(out_dir, f"file_{file_id:05d}.npz")
            tmp = f"{path}.{os.getpid()}.tmp"
            with open(tmp, "wb") as f:
                np.savez(f, row_idx=rows, score=scores)
            os.replace(tmp, path)

            done_rows += rows.size
            rate = done_rows / (time.time() - started)
            eta_hours = (len(todo) - count) * (rows.size / rate) / 3600
            log(f"shard {file_id} ({count}/{len(todo)}): {rate:.2f} rows/s, ETA {eta_hours:.1f} h | {gpu_summary()}")


def cmd_merge(args) -> None:
    manifest = Manifest(args.run_dir, args.data_dir)
    train = np.flatnonzero(manifest.split == SPLIT_TRAIN)
    score = np.full(manifest.split.size, np.nan, dtype=np.float64)
    missing = []
    for file_id in np.unique(manifest.file_id[train]):
        path = os.path.join(args.run_dir, "scores", f"file_{file_id:05d}.npz")
        if not os.path.exists(path):
            missing.append(int(file_id))
            continue
        with np.load(path) as data:
            selected = train[manifest.file_id[train] == file_id]
            if not np.array_equal(data["row_idx"], manifest.row_idx[selected]):
                sys.exit(f"{path} does not match the manifest. Was it produced by another run?")
            score[selected] = data["score"]
    if missing and not args.allow_partial:
        sys.exit(
            f"{len(missing)} shards are unscored (first: {missing[:5]}). Re-submit the score array, "
            "or pass --allow_partial to rank only what was scored."
        )

    scored = train[np.isfinite(score[train])]
    order = scored[np.argsort(-score[scored], kind="stable")]  # rank 1 = most influential
    table = pa.table(
        {
            "file_id": manifest.file_id[order],
            "row_idx": manifest.row_idx[order],
            "winner_col": manifest.winner_col[order],
            "caption": manifest.captions.take(pa.array(order)),
            "score": score[order],
            "influence": -score[order],
            "rank": np.arange(1, order.size + 1, dtype=np.int64),
        }
    )
    path = os.path.join(args.run_dir, "influence.parquet")
    pq.write_table(table, path + ".tmp")
    os.replace(path + ".tmp", path)

    values = score[order]
    missing_rows = int(np.isin(manifest.file_id[train], missing).sum())
    summary = {
        "ranked_rows": int(order.size),
        "train_rows": int(train.size),
        "unscored_shards": len(missing),
        "unreadable_rows": int(train.size - scored.size) - missing_rows,
        "positive_fraction": float((values > 0).mean()) if values.size else None,
        "percentiles_0_1_50_99_100": np.percentile(values, [0, 1, 50, 99, 100]).tolist() if values.size else None,
    }
    with open(os.path.join(args.run_dir, "influence_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    log(f"wrote {path}: {json.dumps(summary)}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p, needs_data_dir=False):
        p.add_argument("--run_dir", required=True, help="Output directory. Never the dataset directory.")
        p.add_argument(
            "--data_dir",
            required=needs_data_dir,
            default=None,
            help="Directory of parquet shards" + ("." if needs_data_dir else ". Defaults to the one in files.json."),
        )

    def loader(p):
        p.add_argument("--batch_size", type=int, default=4, help="Images per UNet batch of batch_size * M.")
        p.add_argument("--num_workers", type=int, default=8, help="JPEG decoding threads.")
        # Memory settings: they do not change the scores, so score may use other values than prepare.
        p.add_argument("--unet_chunk", type=int, default=0, help="Max UNet inputs per pass (0 = batch_size * M).")
        p.add_argument("--gradient_checkpointing", action="store_true", help="Recompute UNet blocks to save memory.")

    p = sub.add_parser("manifest")
    common(p, needs_data_dir=True)
    p.add_argument("--split", default="train")
    p.add_argument("--target_split", default="validation_unique", help="Dataset split used as the target set T.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit_train_rows", type=int, default=0, help="Test runs only: keep this many training rows.")
    p.set_defaults(func=cmd_manifest)

    p = sub.add_parser("prepare")
    common(p)
    loader(p)
    p.add_argument("--pretrained_model_name_or_path", required=True)
    p.add_argument("--unet_init", default="", help="Score at this tuned UNet (train.py --sft output), as in train.py.")
    p.add_argument("--lora_weights", default="", help="Score at tuned LoRA weights; default is a fresh LoRA.")
    p.add_argument("--rank", type=int, default=4, help="Rank of the fresh LoRA.")
    p.add_argument("--layers", choices=["all", "cross"], default="all", help="Fresh LoRA layers (plan's speed fallback: cross).")
    p.add_argument("--timesteps", default=DATAINF_TIMESTEPS, help="One noise draw per entry; the entry count is M.")
    p.add_argument(
        "--aggregate",
        choices=["mean", "concat"],
        default="mean",
        help="mean: average over M draws (PLAN.md Eq. 1). concat: join per-timestep gradients (DataInf notebook).",
    )
    p.add_argument("--resolution", type=int, default=None, help="Default as in train.py: 1024 with --sdxl, else 512.")
    p.add_argument("--sdxl", action="store_true", help="SDXL model, conditioned as in train.py --sdxl.")
    p.add_argument("--vae", default="", help="Separate VAE, as train.py --pretrained_vae_model_name_or_path.")
    p.add_argument("--tf32", action="store_true", help="TF32 matmuls (faster on H100s; slightly less exact).")
    p.add_argument("--seed", type=int, default=0, help="Seed for the shared noise and LoRA init.")
    p.add_argument("--lambda_const", type=float, default=10.0, help="DataInf lambda_const_param.")
    p.add_argument("--curvature_samples", type=int, default=5000)
    p.add_argument("--curvature_files", type=int, default=32)
    p.add_argument("--lambda_samples", type=int, default=256)
    p.set_defaults(func=cmd_prepare)

    p = sub.add_parser("score")
    common(p)
    loader(p)
    p.add_argument("--task_id", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    p.add_argument("--num_tasks", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 1)))
    p.add_argument("--limit_files", type=int, default=0, help="Score at most N shards, e.g. to measure throughput.")
    p.set_defaults(func=cmd_score)

    p = sub.add_parser("merge")
    common(p)
    p.add_argument("--allow_partial", action="store_true", help="Rank only what was scored (plan's subset fallback).")
    p.set_defaults(func=cmd_merge)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
