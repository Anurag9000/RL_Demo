import socket
import json
import io
import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.launch_sarl_waffle_sweep import (ROOT, ensure_gazebo_worker,
                                              execute_sequential, in_container, main)


class SweepContainerRoutingTests(unittest.TestCase):
    def test_dry_run_namespaces_outputs_by_training_seed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = []
            for seed in (457, 458):
                output = io.StringIO()
                with mock.patch("sys.stdout", output), mock.patch(
                        "sys.argv", ["launch_sarl_waffle_sweep.py", "--run-root", str(root),
                                     "--device", "cpu", "--backend", "arena_flatland",
                                     "--seed", str(seed), "--dry-run"]):
                    main()
                rows.append([json.loads(line) for line in output.getvalue().splitlines()])
            self.assertEqual(len(rows[0]), 42)
            self.assertEqual(len(rows[1]), 42)
            for seed, batch in zip((457, 458), rows):
                self.assertEqual(len({row["run_id"] for row in batch}), 42)
                self.assertTrue(all(f"_s{seed}_" in row["run_id"] for row in batch))
                self.assertTrue(all(f"/experiments/{row['run_id']}" in " ".join(row["command"])
                                    for row in batch))
            self.assertTrue({row["run_id"] for row in rows[0]}.isdisjoint(
                {row["run_id"] for row in rows[1]}))

    def test_multi_seed_dry_run_covers_full_matrix_once_per_seed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = io.StringIO()
            with mock.patch("sys.stdout", output), mock.patch(
                    "sys.argv", ["launch_sarl_waffle_sweep.py", "--run-root", str(root),
                                 "--device", "cpu", "--backend", "arena_flatland",
                                 "--seeds", "457", "458", "--dry-run"]):
                main()
            rows = [json.loads(line) for line in output.getvalue().splitlines()]
            self.assertEqual(len(rows), 84)
            self.assertEqual(len({row["run_id"] for row in rows}), 84)
            for seed in (457, 458):
                batch = [row for row in rows if f"_s{seed}_" in row["run_id"]]
                self.assertEqual(len(batch), 42)
                self.assertTrue(all("--seed" in row["command"] and
                                    str(seed) == row["command"][row["command"].index("--seed") + 1]
                                    for row in batch))
            self.assertTrue(all("_a" in row["run_id"] for row in rows))

    def test_prepared_jobs_execute_one_at_a_time_and_stop_after_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            launches = [(f"job{i}", ["fake", str(i)], root / f"{i}.log")
                        for i in range(3)]
            events = []

            class FakeChild:
                def __init__(self, status):
                    self.status = status
                    self.pid = 1234

                def wait(self):
                    events.append(("finish", self.status))
                    return self.status

            def fake_popen(command, **kwargs):
                events.append(("start", command[-1]))
                return FakeChild(int(command[-1]) == 1)

            with mock.patch("scripts.launch_sarl_waffle_sweep.subprocess.Popen",
                            side_effect=fake_popen):
                with self.assertRaisesRegex(SystemExit, "remaining jobs were not launched"):
                    execute_sequential(launches)
            self.assertEqual(events, [("start", "0"), ("finish", 0),
                                      ("start", "1"), ("finish", 1)])
            self.assertTrue((root / "0.log").exists())
            self.assertTrue((root / "1.log").exists())
            self.assertFalse((root / "2.log").exists())

    def test_extracts_and_pins_nested_worker_binary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            def fake_run(command, **kwargs):
                if command[1] == "cp":
                    Path(command[-1]).write_bytes(b"qualified worker")
                    return mock.Mock(returncode=0)
                return mock.Mock(returncode=0)

            with mock.patch("scripts.launch_sarl_waffle_sweep.subprocess.check_output",
                            return_value="container-id"), \
                 mock.patch("scripts.launch_sarl_waffle_sweep.subprocess.run", side_effect=fake_run):
                ensure_gazebo_worker("podman", "worker:test", root)
            worker = root / "build/waffle_gazebo_worker_avoidance_v1"
            self.assertEqual(worker.read_bytes(), b"qualified worker")
            self.assertTrue(worker.stat().st_mode & 0o111)
            with mock.patch("scripts.launch_sarl_waffle_sweep.subprocess.check_output",
                            return_value="container-id"), \
                 mock.patch("scripts.launch_sarl_waffle_sweep.subprocess.run", side_effect=fake_run):
                ensure_gazebo_worker("podman", "worker:test", root)
            self.assertEqual(worker.read_bytes(), b"qualified worker")

    def test_gazebo_mounts_host_worker_runtime_and_flatland_does_not(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            models = ROOT / "gazebo_sim/models"
            remote_client = root / "podman-remote-static"
            remote_client.write_bytes(b"test client")
            remote_client.chmod(0o755)
            socket_path = root / "podman.sock"
            server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            server.bind(str(socket_path))
            try:
                base = ["python3", "train.py", "--backend", "gazebo"]
                gazebo = in_container(base, root, "trainer:qualified", "/bin/true",
                                      "direct", "cpu", "sha256:" + "a" * 64,
                                      "gazebo", "worker:qualified", socket_path,
                                      remote_client)
                joined = " ".join(gazebo)
                self.assertIn("CONTAINER_HOST=unix:///run/podman/podman.sock", joined)
                self.assertIn("WAFFLE_GAZEBO_PODMAN_IMAGE=worker:qualified", joined)
                self.assertIn("WAFFLE_GAZEBO_RESOURCE_PATH=" + str(models), joined)
                self.assertIn(f"{models}:{models}:ro", joined)
                self.assertIn("WAFFLE_GAZEBO_CONTAINER_RESOURCE_PATH=/opt/rl-demo/gazebo_sim/models", joined)
                self.assertIn("/usr/bin/podman:ro", joined)
                self.assertIn(str(socket_path) + ":/run/podman/podman.sock", joined)
                self.assertEqual(gazebo[-2:], base[2:])

                flatland = in_container(base, root, "trainer:qualified", "/bin/true",
                                        "direct", "cpu", "sha256:" + "a" * 64,
                                        "arena_flatland")
                joined_flatland = " ".join(flatland)
                self.assertNotIn("WAFFLE_GAZEBO_PODMAN_IMAGE", joined_flatland)
                self.assertNotIn("podman.sock", joined_flatland)
            finally:
                server.close()


if __name__ == "__main__":
    unittest.main()
