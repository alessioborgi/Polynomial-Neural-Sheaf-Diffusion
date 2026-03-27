import torch


def batched_inv_sqrt_spd(matrix: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Compute the inverse square root of a batch of SPD matrices."""
    evals, evecs = torch.linalg.eigh(matrix)
    evals = evals.clamp_min(eps)
    inv_sqrt = torch.diag_embed(evals.rsqrt())
    return evecs @ inv_sqrt @ evecs.transpose(-1, -2)


def batched_procrustes_align(
    source: torch.Tensor,
    anchor: torch.Tensor,
    proper: bool = True,
) -> torch.Tensor:
    """
    Left-align source tensors to a shared anchor with an orthogonal Procrustes map.
    source: [N, d, C]
    anchor: [d, C]
    """
    if source.dim() != 3 or anchor.dim() != 2:
        raise ValueError("Expected source=[N,d,C] and anchor=[d,C].")

    target = anchor.unsqueeze(0).expand(source.size(0), -1, -1)
    cross_cov = target @ source.transpose(-1, -2)
    u, _, vh = torch.linalg.svd(cross_cov, full_matrices=False)
    rotation = u @ vh

    if proper:
        det = torch.linalg.det(rotation)
        needs_fix = det < 0
        if needs_fix.any():
            fix = torch.ones((source.size(0), source.size(1)), device=source.device, dtype=source.dtype)
            fix[needs_fix, -1] = -1
            rotation = u @ torch.diag_embed(fix) @ vh

    return rotation @ source
