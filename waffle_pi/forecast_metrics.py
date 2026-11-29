"""Evaluation-only detection and prediction metrics with same-tick truth matching."""
import numpy as np
from scipy.optimize import linear_sum_assignment


def constant_velocity(history, steps):
    import torch

    horizon = torch.arange(1, steps + 1, device=history.device).reshape(1, 1, -1, 1)
    return history[:, :, -1:] + (history[:, :, -1:] - history[:, :, -2:-1]) * horizon


def score_forecasts(frames, humans, match_distance=.5):
    scores = dict(truth_samples=0, visible_tracks=0, matched_tracks=0, slot_identity_switches=0,
                  matched_gst_forecasts=0, paired_forecasts=0, gst_ade_sum_m=0., gst_fde_sum_m=0.,
                  cv_ade_sum_m=0., cv_fde_sum_m=0., persistence_ade_sum_m=0., persistence_fde_sum_m=0.)
    previous = {}
    for tick, (pos, visible, gst, valid, cv, cv_valid) in enumerate(frames):
        scores['truth_samples'] += len(humans[tick])
        slots = np.flatnonzero(visible)
        scores['visible_tracks'] += len(slots)
        distances = np.linalg.norm(pos[slots, None] - humans[tick, None], axis=-1)
        costs = np.where(distances <= match_distance, distances, 1e6)
        rows, ids = linear_sum_assignment(costs)
        current = {}
        for row, human in zip(rows, ids):
            if costs[row, human] >= 1e6:
                continue
            slot = slots[row]
            current[slot] = human
            scores['matched_tracks'] += 1
            scores['slot_identity_switches'] += int(slot in previous and previous[slot] != human)
            if not valid[slot]:
                continue
            scores['matched_gst_forecasts'] += 1
            if not cv_valid[slot]:
                continue
            scores['paired_forecasts'] += 1
            actual = humans[tick + 1:tick + 1 + gst.shape[1], human]
            for label, forecast in (('gst', gst[slot]), ('cv', cv[slot]), ('persistence', pos[slot])):
                distance = np.linalg.norm(actual - forecast, axis=-1)
                scores[label + '_ade_sum_m'] += float(distance.mean())
                scores[label + '_fde_sum_m'] += float(distance[-1])
        previous = current
    return scores
