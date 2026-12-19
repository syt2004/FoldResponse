"""Task-independent geometric feedback from observed paper and goal only.

No operation index, teacher time, future state or reference robot command enters
these features. Alignment uses the fixed material panel; aligning the moving
panel would incorrectly hide an unfinished fold. Flips use translation only.
"""
import torch


FEATURE_WIDTH = 38


def masked_quantile(values, mask, q=.9):
    """Linear quantile over a variable-size material mask; empty -> zero."""
    count = mask.sum(-1)
    ordered = values.masked_fill(~mask, torch.inf).sort(-1).values
    rank = (count - 1).clamp_min(0) * q
    lo, hi = rank.floor().long(), rank.ceil().long()
    a = ordered.gather(-1, lo[..., None]).squeeze(-1)
    b = ordered.gather(-1, hi[..., None]).squeeze(-1)
    result = a + (b - a) * (rank - lo)
    return torch.where(count > 0, result, torch.zeros_like(result))


@torch.no_grad()
def goal_progress_features(paper, goal, position_scale=.05, velocity_scale=.05):
    """Return38 bounded features for (..., N,8) paper and (...,8+6N) goal.

    The proper rigid fit matches FoldGoal.measure for nondegenerate fixed
    panels. Degenerate/absent panels use the well-defined translation fit.
    This is a deterministic observation transform, used identically at runtime.
    """
    n = paper.shape[-2]
    if paper.shape[-1] != 8 or goal.shape[-1] != 8 + 6*n:
        raise ValueError('Paper and goal material samples differ')
    if position_scale <= 0 or velocity_scale <= 0:
        raise ValueError('Feature scales must be positive')
    position, velocity = paper[..., :3], paper[..., 3:6]
    target = goal[..., 8+3*n:].reshape(*goal.shape[:-1], n, 3)
    moving = goal[..., 8:8+n] > .5
    fixed = goal[..., 8+n:8+2*n] > .5
    anchor = torch.where(fixed.any(-1, keepdim=True), fixed, torch.ones_like(fixed))
    weight = anchor.to(position.dtype)
    count = weight.sum(-1, keepdim=True)
    tmean = (target * weight[..., None]).sum(-2) / count
    pmean = (position * weight[..., None]).sum(-2) / count
    tc, pc = target-tmean[..., None, :], position-pmean[..., None, :]
    covariance = (tc*weight[..., None]).transpose(-2, -1) @ pc
    u, singular, vh = torch.linalg.svd(covariance)
    correction = torch.ones_like(singular)
    correction[..., -1] = torch.where(torch.linalg.det(u @ vh) < 0, -1., 1.)
    fitted = (u*correction[..., None, :]) @ vh
    identity = torch.eye(3, dtype=position.dtype, device=position.device).expand_as(fitted)
    eligible = ((fixed.sum(-1) >= 3) & (goal[..., 2] < .5)
                & (singular[..., 1] > singular[..., 0].clamp_min(1e-12)*1e-6))
    rotation = torch.where(eligible[..., None, None], fitted, identity)
    residual = position - (tc @ rotation + pmean[..., None, :])
    error = residual.norm(dim=-1)
    speed = velocity.norm(dim=-1)
    parts = []
    for mask in (moving, fixed):
        w = mask.to(position.dtype)
        c = w.sum(-1, keepdim=True).clamp_min(1)
        mean = (residual*w[..., None]).sum(-2)/c
        rms = ((error.square()*w).sum(-1, keepdim=True)/c).sqrt()
        average = (error*w).sum(-1, keepdim=True)/c
        maximum = error.masked_fill(~mask, 0).amax(-1, keepdim=True)
        p90 = masked_quantile(error, mask)[..., None]
        parts.append(torch.cat((mean, rms, average, maximum, p90), -1)/position_scale)
        vmean = (velocity*w[..., None]).sum(-2)/c
        vrms = ((speed.square()*w).sum(-1, keepdim=True)/c).sqrt()
        vp90 = masked_quantile(speed, mask)[..., None]
        parts.append(torch.cat((vmean, vrms, vp90), -1)/velocity_scale)
    parts += [(pmean-tmean)/position_scale, (rotation-identity).flatten(-2),
              torch.stack((moving.any(-1), fixed.any(-1)), -1).to(position.dtype)]
    return torch.cat(parts, -1).clamp(-10, 10)
