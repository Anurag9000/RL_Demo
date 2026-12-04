"""Regression coverage for simulator asset identity and resume log rollback."""
import json

from scripts.train_sarl_waffle import reconcile_validation_records
from sarl_waffle.checkpoint import file_digests, tree_files


def test_tree_identity_includes_map_metadata_and_image(tmp_path):
    asset_dir = tmp_path / "arena_map"
    asset_dir.mkdir()
    (asset_dir / "map.world.yaml").write_text("layers: []\n")
    (asset_dir / "map.yaml").write_text("image: empty_map.png\n")
    image = asset_dir / "empty_map.png"
    image.write_bytes(b"first map image")

    files = tree_files(asset_dir, "arena_map")
    assert set(files) == {
        "arena_map/map.world.yaml", "arena_map/map.yaml", "arena_map/empty_map.png"
    }
    original = file_digests(files)
    image.write_bytes(b"changed map image")
    assert file_digests(tree_files(asset_dir, "arena_map")) != original


def test_validation_log_is_rolled_back_to_checkpoint_boundary(tmp_path):
    path = tmp_path / "validation.jsonl"
    rows = [
        {"episode": 0, "success_rate": 0.2},
        {"episode": 1000, "success_rate": 0.95},
        {"episode": 2000, "success_rate": 0.99},
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))

    reconcile_validation_records(path, 1000, rows[1])

    assert [json.loads(line) for line in path.read_text().splitlines()] == rows[:2]


def test_validation_log_materializes_checkpoint_record_and_clears_future_rows(tmp_path):
    path = tmp_path / "validation.jsonl"
    path.write_text(json.dumps({"episode": 1000, "success_rate": 0.95}) + "\n")

    reconcile_validation_records(path, 0, {"episode": 0, "success_rate": 0.1})

    assert [json.loads(line) for line in path.read_text().splitlines()] == [
        {"episode": 0, "success_rate": 0.1}
    ]
