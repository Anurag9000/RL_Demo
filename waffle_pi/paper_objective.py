"""Reward terms from the CrowdNav++ paper for the policy-only experiment."""
import torch


def progress_reward(before, after):
    return 2.0 * (before - after)


def forecast_reward(collision_idx, finished, collision_penalty):
    steps = torch.arange(1, collision_idx.shape[-1] + 1, device=collision_idx.device)
    values = collision_idx.to(torch.float32) * (float(collision_penalty) / (2.0 ** steps))
    return values.reshape(collision_idx.shape[0], -1).amin(dim=1).masked_fill(finished, 0.)
