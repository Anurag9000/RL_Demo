"""Verify RL continuation in a fresh Python process, not just in-process."""
import json
import random
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sarl_waffle.checkpoint import capture, restore
from third_party.sarl.crowd_nav.utils.memory import ReplayMemory


def objects(seed):
    torch.manual_seed(seed)
    model = torch.nn.Linear(2, 1)
    target = torch.nn.Linear(2, 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    memory = ReplayMemory(16)
    scenarios = SimpleNamespace(env=SimpleNamespace(
        case_counter={"train": 1_000, "val": 100, "test": 0}))
    backend = SimpleNamespace(rng=np.random.default_rng(seed), episode=1_000)
    return model, target, optimizer, memory, scenarios, backend


def continue_once(model, optimizer, memory, scenarios, backend):
    # Exercise the same state sources that affect the next training transition.
    sample_ids = random.sample(range(len(memory)), 2)
    numpy_draw = float(np.random.random())
    torch_draw = torch.rand(3).tolist()
    backend_draw = float(backend.rng.random())
    batch = torch.stack([memory[index][0] for index in sample_ids])
    target = torch.stack([memory[index][1] for index in sample_ids])
    optimizer.zero_grad()
    loss = ((model(batch) - target) ** 2).mean()
    loss.backward()
    optimizer.step()
    return {
        "sample_ids": sample_ids,
        "numpy_draw": numpy_draw,
        "torch_draw": torch_draw,
        "backend_draw": backend_draw,
        "case_counter": scenarios.env.case_counter,
        "backend_episode": backend.episode,
        "parameters": [p.detach().tolist() for p in model.parameters()],
        "optimizer_state_entries": len(optimizer.state_dict()["state"]),
    }


def worker(mode, checkpoint, expected):
    model, target, optimizer, memory, scenarios, backend = objects(31 if mode == "write" else 991)
    random.seed(31 if mode == "write" else 991)
    np.random.seed(31 if mode == "write" else 991)
    torch.manual_seed(31 if mode == "write" else 991)
    if mode == "write":
        for index in range(8):
            memory.push((torch.tensor([float(index), float(index + 1)]),
                         torch.tensor([float(index) / 3])))
        # Ensure Adam has real moments to restore, not only a fresh state dict.
        optimizer.zero_grad()
        model(torch.ones(1, 2)).sum().backward()
        optimizer.step()
        with torch.no_grad():
            for parameter in target.parameters():
                parameter.fill_(.125)
        state = capture("reinforcement_learning", 1_000, 2, model, optimizer,
                        target, memory, scenarios, backend,
                        last_validation_episode=1_000,
                        last_validation_record={"episode": 1_000,
                                                "successes": 73,
                                                "collisions": 9,
                                                "timeouts": 18})
        torch.save(state, checkpoint)
        result = continue_once(model, optimizer, memory, scenarios, backend)
        Path(expected).write_text(json.dumps(result, sort_keys=True))
        return

    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    progress = restore(state, model, optimizer, target, memory, scenarios, backend)
    assert progress == ("reinforcement_learning", 1_000, 2, 1_000,
                       {"episode": 1_000, "successes": 73,
                        "collisions": 9, "timeouts": 18})
    assert len(memory) == 8 and memory.position == 8
    assert scenarios.env.case_counter == {"train": 1_000, "val": 100, "test": 0}
    assert backend.episode == 1_000
    assert all(torch.equal(value, target.state_dict()[key])
               for key, value in state["target_model"].items())
    actual = continue_once(model, optimizer, memory, scenarios, backend)
    assert actual == json.loads(Path(expected).read_text())


def test_checkpoint_continues_identically_across_process_boundary(tmp_path):
    checkpoint = tmp_path / "temporary-recovery.pt"
    expected = tmp_path / "expected-continuation.json"
    for mode in ("write", "restore"):
        subprocess.run([sys.executable, str(Path(__file__).resolve()), mode,
                        str(checkpoint), str(expected)], cwd=ROOT, check=True,
                       capture_output=True, text=True)
    assert not checkpoint.exists() or checkpoint.stat().st_size > 0


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] in ("write", "restore"):
        worker(sys.argv[1], sys.argv[2], sys.argv[3])
    else:
        import tempfile
        with tempfile.TemporaryDirectory(prefix="sarl-resume-process-") as directory:
            test_checkpoint_continues_identically_across_process_boundary(Path(directory))
        print("PASS bit-identical next update and RNG/replay/counter/validation restore across processes")
