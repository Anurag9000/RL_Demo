"""Use original SARL pooling with a variable number of observed people.

A negative human radius marks a missing slot in the replay tensor. Those slots
are removed before calling the original network, so real-person attention is
unchanged. With no detections, the interaction feature is zero and the
original planning module still evaluates the measured robot state.
"""
import torch
from torch import nn


class ObservedValue(nn.Module):
    def __init__(self, original):
        super().__init__()
        self.original = original

    def forward(self, state):
        if state.ndim != 3 or state.shape[1] < 1 or state.shape[2] < 13:
            raise ValueError("expected batched SARL features")
        values = []
        for sample in state:
            valid = sample[:, 10] >= 0
            if valid.any():
                values.append(self.original(sample[valid].unsqueeze(0)))
            else:
                own = sample[:1, :self.original.self_state_dim]
                crowd_size = self.original.mlp3[0].in_features - self.original.self_state_dim
                empty = own.new_zeros((1, crowd_size))
                values.append(self.original.mlp3(torch.cat((own, empty), dim=1)))
        return torch.cat(values, dim=0)
