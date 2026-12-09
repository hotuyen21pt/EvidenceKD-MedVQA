"""Consistency and attention losses — spec 2026-12-09 §5.2-5.3 (C1-C3, AT1).

Pure tensor math, no model: ``compute_losses`` gathers the inputs.

* C1 ``js_divergence`` — two phrasings of one question should give the same
  pointer and Yes/No distributions.
* C2 ``cross_consistency`` — for a question about class X, ``P(yes)``,
  ``sigmoid(finding[X])`` and ``1 - pi(NO_SUPPORT)`` should agree, and the
  pointer should not put mass on regions labelled with another class.
* C3 ``image_margin`` — the same question must be more "yes" on an image with
  X than on one without it (hinge on the yes-logit difference).
* AT1 ``attention_target_kl`` — question→region attention should cover the
  regions that answer the question (G, the pointer's target).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

_EPS = 1e-8


def _rows(x: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    return x if mask is None else x[mask]


def _zero(like: torch.Tensor) -> torch.Tensor:
    return like.sum() * 0.0


def js_divergence(p_logits: torch.Tensor, q_logits: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Jensen-Shannon divergence between softmax(p) and softmax(q), mean over the selected rows."""
    p_logits, q_logits = _rows(p_logits, mask), _rows(q_logits, mask)
    if p_logits.shape[0] == 0:
        return _zero(p_logits)
    p, q = torch.softmax(p_logits.float(), -1), torch.softmax(q_logits.float(), -1)
    m = 0.5 * (p + q)
    lm = torch.log(m.clamp_min(_EPS))
    kl_p = (p * (torch.log(p.clamp_min(_EPS)) - lm)).sum(-1)
    kl_q = (q * (torch.log(q.clamp_min(_EPS)) - lm)).sum(-1)
    return (0.5 * (kl_p + kl_q)).mean()


def cross_consistency(yes_logits: torch.Tensor, finding_logit_asked: torch.Tensor, ptr_logits: torch.Tensor,
                      region_class: torch.Tensor, asked: torch.Tensor) -> torch.Tensor:
    """Mean of ``|P(yes) - sigma(f_X)| + |P(yes) - (1 - pi_null)| + sum_{class_j != X} pi_j``.

    ``ptr_logits`` is ``(B, Mf + 1)`` with the null slot last; ``region_class``
    ``(B, Mf)`` the class id of each finding region (padding is ignored through
    its ~0 pointer mass).
    """
    if yes_logits.shape[0] == 0:
        return _zero(yes_logits)
    p_yes = torch.softmax(yes_logits.float(), -1)[:, 1]
    s_f = torch.sigmoid(finding_logit_asked.float())
    pi = torch.softmax(ptr_logits.float(), -1)
    null = pi[:, -1]
    off = (pi[:, :-1] * (region_class != asked[:, None]).float()).sum(-1)
    return ((p_yes - s_f).abs() + (p_yes - (1.0 - null)).abs() + off).mean()


def yes_logit(logits: torch.Tensor) -> torch.Tensor:
    return logits[..., 1] - logits[..., 0]


def image_margin(yes_pos_logit: torch.Tensor, yes_neg_logit: torch.Tensor, margin: float = 2.0) -> torch.Tensor:
    """Mean ``relu(m - (yes(I) - yes(J)))`` over pairs; inputs are the (B, 2) Yes/No logits."""
    if yes_pos_logit.shape[0] == 0:
        return _zero(yes_pos_logit)
    return F.relu(margin - (yes_logit(yes_pos_logit.float()) - yes_logit(yes_neg_logit.float()))).mean()


def attention_target_kl(attn_regions: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """``KL(uniform over target || attention renormalised over the valid finding regions)``.

    Rows with no target region (negatives, no matching region) are skipped.
    """
    target = target.float() * mask
    has = target.sum(-1) > 0
    if not has.any():
        return _zero(attn_regions)
    a = attn_regions[has].float() * mask[has]
    a = a / a.sum(-1, keepdim=True).clamp_min(_EPS)
    u = target[has] / target[has].sum(-1, keepdim=True)
    kl = (u * (torch.log(u.clamp_min(_EPS)) - torch.log(a.clamp_min(_EPS)))) * (u > 0)
    return kl.sum(-1).mean()
