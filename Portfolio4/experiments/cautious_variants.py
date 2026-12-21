"""Local cautious-AdamW variants for the week-2 gap diagnostics.

The base update is the classic per-parameter loop from the vendored
coptim.c_adamw (foreach=False), i.e. the paper's Algorithm 2 without the
distributed machinery. Only the mask rescale rule differs between variants:

- rescale="mean": mask / mask.mean().clamp(min=1e-3)  (timm rule, what the
  official code ships with; kept here so all variants share one code path)
- rescale="alg2": mask * numel / (mask.sum() + 1)   (the paper's Algorithm 2
  rule, also the original official implementation before the timm switch)
- rescale="none": mask unchanged (alpha = 1, mask without rescale)

Update order, bias correction and weight decay follow the vendored loop
exactly, so runs are comparable across variants.
"""
import math

import torch
from torch.optim import Optimizer


class CautiousAdamWVariant(Optimizer):
    """AdamW with the cautious mask and a configurable rescale rule."""

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8,
                 weight_decay=0.0, rescale="mean"):
        """Same argument checks as the vendored AdamW, plus the rescale rule."""
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta parameter: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta parameter: {betas[1]}")
        defaults = {"lr": lr, "betas": betas, "eps": eps, "weight_decay": weight_decay}
        super().__init__(params, defaults)
        self.rescale = rescale

    @torch.no_grad()    # AI-supported - google gemini
    def step(self, closure=None):
        """One AdamW update with the cautious mask applied on top."""
        # optional closure, standard torch optimizer protocol
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            for p in group["params"]:
                # params without a gradient are left untouched
                if p.grad is None:
                    continue

                grad = p.grad
                state = self.state[p]
                # lazy state init, exactly like the vendored classic loop
                if "step" not in state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(grad)
                    state["exp_avg_sq"] = torch.zeros_like(grad)

                exp_avg, exp_avg_sq = state["exp_avg"], state["exp_avg_sq"]
                state["step"] += 1

                # decoupled weight decay, as in the vendored loop
                if group["weight_decay"] > 0.0:
                    p.add_(p, alpha=(-group["lr"] * group["weight_decay"]))

                # first and second moment estimates, updated in place
                exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
                denom = exp_avg_sq.sqrt().add_(group["eps"])

                # Adam bias correction folded into the step size
                step_size = group["lr"]
                bias_correction1 = 1.0 - beta1 ** state["step"]
                bias_correction2 = 1.0 - beta2 ** state["step"]
                step_size = step_size * math.sqrt(bias_correction2) / bias_correction1

                # the cautious mask: keep only coordinates where momentum and
                # current gradient agree in sign, then apply the rescale rule
                mask = (exp_avg * grad > 0).to(grad.dtype)
                if self.rescale == "mean":
                    mask.div_(mask.mean().clamp(min=1e-3))
                elif self.rescale == "alg2":
                    mask.mul_(p.numel() / (mask.sum() + 1))
                # "none": alpha = 1, no rescale

                # the usual Adam direction, now masked and rescaled
                norm_grad = (exp_avg * mask) / denom
                p.add_(norm_grad, alpha=-step_size)
        return loss
