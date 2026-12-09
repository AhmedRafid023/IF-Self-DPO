"""DataInf (Kwon et al., ICLR 2024) over LoRA parameters of the SD UNet, in bounded memory.

The estimator is the one in https://github.com/ykwon0407/DataInf (``src/influence.py``,
``IFEngine.compute_hvp_proposed`` and ``compute_IF``). For each LoRA weight tensor ``l``:

    v_l      = mean gradient of the target loss
    lambda_l = mean_i mean_j (g_ilj ** 2) / lambda_const_param
    C_il     = (v_l . g_il) / (lambda_l + ||g_il||^2)
    hvp_l    = mean_i (v_l - C_il * g_il) / lambda_l
    I_i      = - sum_l hvp_l . g_il

The score used for ranking is ``s_i = -I_i`` (PLAN.md, Eq. 1).

``IFEngine`` keeps every sample's gradient in a dict, which needs over 1 TB here. This module
computes the same quantities with running sums, so it holds three vectors per weight tensor
and one batch of per-sample gradients. tests/test_influence.py checks it against the
reference formulas.

Per-sample gradients come from hooks rather than one backward pass per sample. Each batch
element's gradient is separable because SD's UNet uses GroupNorm and attention, neither of
which mixes samples. For a LoRA layer ``y = base(x) + (x A^T) B^T`` and ``b = dLoss/dy``:

    dLoss/dB = sum_t b_t (A x_t)^T       dLoss/dA = sum_t (B^T b_t) x_t^T

A fresh LoRA has ``B = 0``, so ``dLoss/dA = 0`` and the hooks do not alter the UNet's output.
``dLoss/dB`` is then a random low-rank sketch of the base layer's weight gradient.
"""
from __future__ import annotations

import re
from typing import Dict, Iterator, Optional, Tuple

import torch

Grads = Dict[str, torch.Tensor]
LoRA = Dict[str, Dict[str, Optional[torch.Tensor]]]

_LORA_KEY = re.compile(
    r"^(?:unet\.|base_model\.model\.)*(?P<module>.*attn[12])\.(?:processor\.)?"
    r"(?P<linear>to_q|to_k|to_v|to_out(?:\.0)?)(?:_lora|\.lora|\.lora_layer)?\."
    r"(?P<kind>down|up|lora_A|lora_B)(?:\.default)?\.weight$"
)


def attention_linears(unet, layers: str = "all") -> Iterator[Tuple[str, torch.nn.Linear]]:
    """Yield the layers LoRA adapts: to_q, to_k, to_v and to_out.0 of each attention block."""
    for name, module in unet.named_modules():
        if not hasattr(module, "to_q") or (layers == "cross" and not name.endswith("attn2")):
            continue
        yield f"{name}.to_q", module.to_q
        yield f"{name}.to_k", module.to_k
        yield f"{name}.to_v", module.to_v
        yield f"{name}.to_out.0", module.to_out[0]


def fresh_lora(unet, rank: int, seed: int, layers: str = "all") -> LoRA:
    """Fresh LoRA: gaussian ``down`` with std 1/rank, zero ``up`` (stored as None)."""
    generator = torch.Generator().manual_seed(seed)
    return {
        name: {"down": torch.randn(rank, linear.in_features, generator=generator) / rank, "up": None}
        for name, linear in attention_linears(unet, layers)
    }


def load_lora(path: str, unet) -> LoRA:
    """Load tuned LoRA weights: diffusers attn-processor, diffusers or PEFT key names.

    Assumes ``alpha == rank`` (network scale 1), the default for the diffusers and DataInf trainers.
    """
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file

        state = load_file(path)
    else:
        state = torch.load(path, map_location="cpu")

    lora: LoRA = {}
    ignored = []
    for key, value in state.items():
        match = _LORA_KEY.match(key)
        if match is None:
            ignored.append(key)
            continue
        linear = match["linear"]
        layer = f"{match['module']}.{'to_out.0' if linear.startswith('to_out') else linear}"
        kind = "down" if match["kind"] in ("down", "lora_A") else "up"
        lora.setdefault(layer, {})[kind] = value.float()

    known = {name for name, _ in attention_linears(unet)}
    unknown = sorted(set(lora) - known)
    incomplete = sorted(name for name, weights in lora.items() if set(weights) != {"down", "up"})
    if not lora or unknown or incomplete:
        raise ValueError(
            f"Could not map {path} onto the UNet: {len(lora)} layers parsed, "
            f"unknown={unknown[:3]}, incomplete={incomplete[:3]}"
        )
    # Ignored UNet weights or alpha values would mean the scored model is not the tuned one.
    ranks = sorted({weights["down"].shape[0] for weights in lora.values()})
    print(f"LoRA {path}: {len(lora)} layers, rank {ranks}, {len(ignored)} keys ignored {ignored[:3]}", flush=True)
    return lora


class PerSampleLoRAGrads:
    """Per-sample LoRA gradients of the denoising loss over shared noise and timesteps.

    ``chunk`` caps how many of the batch * M UNet inputs go through one forward/backward pass
    (0 = all at once); SDXL at 1024 px needs this to fit in memory. Each input's gradient is
    separable, so the result does not depend on ``chunk``. Gradient checkpointing on the UNet
    is supported: diffusers recomputes blocks non-reentrantly, and hooks fired by the
    recomputation never receive a gradient.
    """

    def __init__(
        self, unet, scheduler, lora: LoRA, noise: torch.Tensor, timesteps: torch.Tensor, aggregate="mean", chunk=0
    ):
        if aggregate not in ("mean", "concat"):
            raise ValueError(f"Unknown aggregate {aggregate!r}")
        self.unet, self.scheduler, self.noise, self.timesteps = unet, scheduler, noise, timesteps
        self.aggregate = aggregate
        self.chunk = chunk
        self.num_draws = timesteps.numel()
        self._pass: Grads = {}
        self._expected = set()
        self._handles = []
        device = noise.device
        for name, linear in attention_linears(unet):
            if name in lora:
                down = lora[name]["down"].to(device)
                up = lora[name]["up"]
                self._expected.add(f"{name}.up")
                if up is not None:
                    self._expected.add(f"{name}.down")
                self._handles.append(
                    linear.register_forward_hook(self._make_hook(name, down, None if up is None else up.to(device)))
                )

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles = []

    def _make_hook(self, name: str, down: torch.Tensor, up: Optional[torch.Tensor]):
        def forward_hook(module, inputs, output):
            x = inputs[0]
            flat_x = x.reshape(x.shape[0], -1, x.shape[-1]).detach()
            projected = flat_x @ down.T  # (elements, tokens, rank)
            if up is not None:
                output = output + (x @ down.T) @ up.T
            if not output.requires_grad:
                # No gradient can reach this call (e.g. under no_grad). __call__ checks that
                # every layer still received one, so a missing grad path cannot go unnoticed.
                return output if up is not None else None

            if up is None:
                # Only the small projection is kept alive, not the layer input, so gradient
                # checkpointing still saves memory.
                def backward_hook(b):
                    b = b.reshape(b.shape[0], -1, b.shape[-1])
                    self._pass[f"{name}.up"] = (b.transpose(1, 2) @ projected).flatten(1).double()
            else:
                def backward_hook(b):
                    b = b.reshape(b.shape[0], -1, b.shape[-1])
                    self._pass[f"{name}.up"] = (b.transpose(1, 2) @ projected).flatten(1).double()
                    self._pass[f"{name}.down"] = ((b @ up).transpose(1, 2) @ flat_x).flatten(1).double()

            output.register_hook(backward_hook)
            return output if up is not None else None

        return forward_hook

    def __call__(
        self, latents: torch.Tensor, encoder_hidden_states: torch.Tensor, added_cond_kwargs: Optional[dict] = None
    ) -> Grads:
        """Return ``{weight_name: (batch, params)}`` for one batch.

        ``added_cond_kwargs`` holds SDXL's per-sample ``text_embeds`` and ``time_ids``.
        """
        batch_size = latents.shape[0]
        latents = latents.repeat_interleave(self.num_draws, dim=0)
        noise = self.noise.repeat(batch_size, 1, 1, 1)
        timesteps = self.timesteps.repeat(batch_size)
        # These inputs only exist to give autograd a path; no UNet parameter stores a gradient.
        noisy = self.scheduler.add_noise(latents, noise, timesteps).detach()
        context = encoder_hidden_states.repeat_interleave(self.num_draws, dim=0).detach()
        added = {k: v.repeat_interleave(self.num_draws, dim=0) for k, v in (added_cond_kwargs or {}).items()}

        total = noisy.shape[0]
        step = self.chunk if self.chunk > 0 else total
        parts: Dict[str, list] = {name: [] for name in self._expected}
        for start in range(0, total, step):
            part = slice(start, min(start + step, total))
            self._pass = {}
            x = noisy[part].clone().requires_grad_(True)
            c = context[part].clone().requires_grad_(True)
            kwargs = {"added_cond_kwargs": {k: v[part] for k, v in added.items()}} if added else {}
            prediction = self.unet(x, timesteps[part], c, **kwargs).sample
            losses = (prediction - noise[part]).pow(2).mean(dim=[1, 2, 3])
            torch.autograd.grad(losses.sum(), [x, c])
            if set(self._pass) != self._expected:
                missing = sorted(self._expected - set(self._pass))
                raise RuntimeError(f"No gradient reached {len(missing)} LoRA layers, e.g. {missing[:3]}.")
            for name in self._expected:
                parts[name].append(self._pass.pop(name))

        grads: Grads = {}
        for name, chunks in parts.items():
            per_element = torch.cat(chunks).reshape(batch_size, self.num_draws, -1)
            grads[name] = per_element.mean(dim=1) if self.aggregate == "mean" else per_element.flatten(1)
        return grads


class StreamingDataInf:
    """Accumulate v, lambda and the hvp from a stream of per-sample gradients."""

    def __init__(self, lambda_const_param: float = 10.0):
        self.lambda_const_param = lambda_const_param
        self.v: Grads = {}
        self.num_target = 0
        self.lam: Grads = {}
        self.num_lambda = 0
        self._curvature: Grads = {}
        self.num_curvature = 0

    def update_target(self, grads: Grads) -> None:
        for name, g in grads.items():
            self.v[name] = self.v.get(name, 0) + g.sum(dim=0)
        self.num_target += next(iter(grads.values())).shape[0]

    def finalize_target(self) -> None:
        self.v = {name: total / self.num_target for name, total in self.v.items()}

    def update_lambda(self, grads: Grads) -> None:
        for name, g in grads.items():
            self.lam[name] = self.lam.get(name, 0) + g.pow(2).mean(dim=1).sum()
        self.num_lambda += next(iter(grads.values())).shape[0]

    def finalize_lambda(self) -> None:
        self.lam = {name: s / self.num_lambda / self.lambda_const_param for name, s in self.lam.items()}

    def update_curvature(self, grads: Grads) -> None:
        for name, g in grads.items():
            c = (g @ self.v[name]) / (self.lam[name] + g.pow(2).sum(dim=1))
            self._curvature[name] = self._curvature.get(name, 0) + (c.unsqueeze(1) * g).sum(dim=0)
        self.num_curvature += next(iter(grads.values())).shape[0]

    def hvp(self) -> Grads:
        """``(v - mean_i C_i g_i) / lambda``. A weight whose gradient is always 0 gets hvp 0."""
        result = {}
        for name, v in self.v.items():
            lam = self.lam[name]
            result[name] = (
                (v - self._curvature[name] / self.num_curvature) / lam if lam > 0 else torch.zeros_like(v)
            )
        return result


def benefit_scores(grads: Grads, hvp: Grads) -> torch.Tensor:
    """``s_i = -I_i = sum_l hvp_l . g_il``. Larger is predicted to lower the target loss more."""
    return sum(g @ hvp[name] for name, g in grads.items())
