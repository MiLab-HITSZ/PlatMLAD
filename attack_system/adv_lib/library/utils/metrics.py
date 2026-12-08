"""Metric helpers for perturbation analysis."""

from __future__ import annotations

import torch


def compute_perturbation_norms(
    clean_inputs: torch.Tensor,
    adv_inputs: torch.Tensor,
) -> dict[str, float | list[float]]:
    """Compute basic perturbation statistics for the generated examples."""

    delta = (adv_inputs - clean_inputs).detach()
    flat_delta = delta.reshape(delta.size(0), -1)
    abs_flat_delta = flat_delta.abs()
    linf = abs_flat_delta.amax(dim=1)
    l2 = flat_delta.norm(p=2, dim=1)
    l1 = abs_flat_delta.sum(dim=1)
    l0 = abs_flat_delta.ne(0).sum(dim=1)
    # RMSD 按 [0,255] 像素口径计算：扰动本身视为 [-1,1] 量纲（输入可在 [0,1] 内
    # 双向变化），[-1,1] 满量程 2 对应 255 个像素值，故换算系数为 255/2，
    # 与参考实现 (x/2+0.5)*255 的差分口径一致。
    rmsd = flat_delta.mul(255.0 / 2.0).pow(2).mean(dim=1).sqrt()
    return {
        "linf": linf.cpu().tolist(),
        "l2": l2.cpu().tolist(),
        "l1": l1.cpu().tolist(),
        "l0": l0.cpu().tolist(),
        "rmsd": rmsd.cpu().tolist(),
        "linf_mean": linf.mean().item(),
        "l2_mean": l2.mean().item(),
        "l1_mean": l1.mean().item(),
        "l0_mean": l0.to(torch.float32).mean().item(),
        "rmsd_mean": rmsd.mean().item(),
    }
