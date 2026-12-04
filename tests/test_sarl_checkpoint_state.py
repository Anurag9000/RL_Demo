"""Directly verify the learner, replay, scenario, backend, and RNG snapshot."""
import random
from types import SimpleNamespace

import numpy as np
import torch

from sarl_waffle.checkpoint import capture, restore
from third_party.sarl.crowd_nav.utils.memory import ReplayMemory


def test_checkpoint_restores_optimizer_replay_counters_and_random_streams():
    random.seed(19)
    np.random.seed(19)
    torch.manual_seed(19)
    model = torch.nn.Linear(2, 1)
    target = torch.nn.Linear(2, 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    loss = model(torch.ones(1, 2)).sum()
    loss.backward()
    optimizer.step()
    replay = ReplayMemory(8)
    replay.push((torch.tensor([1., 2.]), torch.tensor([3.])))
    scenarios = SimpleNamespace(env=SimpleNamespace(case_counter={"train": 7, "val": 4, "test": 2}))
    backend = SimpleNamespace(rng=np.random.default_rng(23), episode=11)
    state = capture("reinforcement_learning", 7, 2, model, optimizer, target, replay,
                    scenarios, backend, last_validation_episode=0,
                    last_validation_record={"episode": 0, "successes": 95})

    expected = (random.random(), np.random.random(), torch.rand(3))
    random.seed(919)
    np.random.seed(919)
    torch.manual_seed(919)
    restored_model = torch.nn.Linear(2, 1)
    restored_target = torch.nn.Linear(2, 1)
    restored_optimizer = torch.optim.Adam(restored_model.parameters(), lr=.001)
    restored_memory = ReplayMemory(8)
    restored_scenarios = SimpleNamespace(
        env=SimpleNamespace(case_counter={"train": 0, "val": 0, "test": 0}))
    restored_backend = SimpleNamespace(rng=np.random.default_rng(1), episode=0)
    progress = restore(state, restored_model, restored_optimizer, restored_target,
                       restored_memory, restored_scenarios, restored_backend)

    assert progress == ("reinforcement_learning", 7, 2, 0,
                        {"episode": 0, "successes": 95})
    assert all(torch.equal(model.state_dict()[key], restored_model.state_dict()[key])
               for key in model.state_dict())
    assert all(torch.equal(target.state_dict()[key], restored_target.state_dict()[key])
               for key in target.state_dict())
    assert len(restored_optimizer.state_dict()["state"]) == len(optimizer.state_dict()["state"]) == 2
    assert restored_memory.position == replay.position and len(restored_memory) == 1
    assert torch.equal(restored_memory[0][0], replay[0][0])
    assert restored_scenarios.env.case_counter == scenarios.env.case_counter
    assert restored_backend.episode == backend.episode
    assert restored_backend.rng.random() == backend.rng.random()
    actual = (random.random(), np.random.random(), torch.rand(3))
    assert actual[0] == expected[0] and actual[1] == expected[1]
    assert torch.equal(actual[2], expected[2])


if __name__ == "__main__":
    test_checkpoint_restores_optimizer_replay_counters_and_random_streams()
    print("PASS complete SARL learner-state restoration")
