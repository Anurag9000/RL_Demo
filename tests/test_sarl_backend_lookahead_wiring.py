"""Static contract checks for shared SARL candidate-clearance lookahead."""
import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def method_calls(path, class_name, method_name):
    tree = ast.parse(path.read_text())
    cls = next(node for node in tree.body
               if isinstance(node, ast.ClassDef) and node.name == class_name)
    method = next(node for node in cls.body
                  if isinstance(node, ast.FunctionDef) and node.name == method_name)
    return {node.func.id for node in ast.walk(method)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)}


def test_gazebo_and_flatland_candidate_rewards_use_shared_swept_clearance():
    assert {"swept_observed_clearance", "sarl_swept_reward"} <= method_calls(
        ROOT / "sarl_waffle/gazebo_env.py", "PaperGazebo", "onestep_lookahead")
    assert {"swept_observed_clearance", "sarl_swept_reward"} <= method_calls(
        ROOT / "sarl_waffle/arena_flatland_env.py", "PaperArenaFlatland", "onestep_lookahead")


def test_flatland_swept_samples_use_the_configured_arena_physics_step():
    source = (ROOT / "sarl_waffle/arena_flatland_env.py").read_text()
    tree = ast.parse(source)
    assignments = [node for node in ast.walk(tree)
                   if isinstance(node, ast.Assign)
                   and any(isinstance(target, ast.Name) and
                           target.id == "ARENA_PHYSICS_STEP_S" for target in node.targets)]
    assert len(assignments) == 1
    assert isinstance(assignments[0].value, ast.Constant)
    assert assignments[0].value.value == 0.01
    assert "self.physics_step_s = ARENA_PHYSICS_STEP_S" in source
