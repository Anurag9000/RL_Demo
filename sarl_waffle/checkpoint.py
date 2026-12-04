"""Episode-boundary SARL checkpoint state.

Only load checkpoints produced by this project: torch serialization uses pickle.
The caller owns atomic persistence and validates the run configuration.
"""
import copy
import hashlib
import random
from pathlib import Path
import numpy as np
import torch

SCHEMA = 'sarl_episode_checkpoint_v2'
CHECKPOINT_FIELDS = {
    'schema', 'stage', 'episode', 'streak', 'last_validation_episode',
    'last_validation_record', 'model', 'optimizer', 'target_model', 'memory',
    'memory_position', 'memory_capacity', 'case_counter', 'numpy_rng',
    'python_rng', 'torch_rng', 'cuda_rng', 'backend_rng', 'backend_episode',
}


def file_digests(paths):
    """Bind recovery to named source, configuration and model files."""
    result = {}
    for name, path in sorted(paths.items()):
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError('checkpoint identity input missing: %s' % path)
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(chunk)
        result[name] = digest.hexdigest()
    return result


def tree_files(directory, prefix):
    """Return every regular file under a simulator asset directory for identity hashing."""
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError('checkpoint identity directory missing: %s' % directory)
    files = {prefix + '/' + path.relative_to(directory).as_posix(): path
             for path in sorted(directory.rglob('*')) if path.is_file()}
    if not files:
        raise FileNotFoundError('checkpoint identity directory contains no files: %s' % directory)
    return files


def capture(stage, episode, streak, model, optimizer, target_model, memory, scenarios,
            backend_world=None, last_validation_episode=-1, last_validation_record=None):
    if (stage not in ('imitation_data', 'reinforcement_learning')
            or type(episode) is not int or episode < 0
            or type(streak) is not int or streak < 0
            or type(last_validation_episode) is not int or last_validation_episode < -1
            or last_validation_episode > episode):
        raise ValueError('invalid checkpoint progress')
    if ((last_validation_episode == -1) != (last_validation_record is None)
            or (last_validation_record is not None
                and (not isinstance(last_validation_record, dict)
                     or last_validation_record.get('episode') != last_validation_episode))
            or (streak > 0 and last_validation_record is None)
            or (stage == 'imitation_data'
                and (last_validation_episode != -1 or streak != 0))):
        raise ValueError('validation checkpoint progress is inconsistent')
    if stage == 'reinforcement_learning' and target_model is None:
        raise ValueError('RL checkpoint requires a target model')
    return {
        'schema': SCHEMA, 'stage': stage, 'episode': int(episode), 'streak': int(streak),
        'last_validation_episode': int(last_validation_episode),
        'last_validation_record': copy.deepcopy(last_validation_record),
        'model': copy.deepcopy(model.state_dict()),
        'optimizer': copy.deepcopy(optimizer.state_dict()),
        'target_model': copy.deepcopy(target_model.state_dict()) if target_model is not None else None,
        'memory': copy.deepcopy(memory.memory), 'memory_position': int(memory.position),
        'memory_capacity': int(memory.capacity),
        'case_counter': copy.deepcopy(scenarios.env.case_counter),
        'numpy_rng': np.random.get_state(), 'python_rng': random.getstate(),
        'torch_rng': torch.get_rng_state(),
        'cuda_rng': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        'backend_rng': copy.deepcopy(backend_world.rng.bit_generator.state) if backend_world is not None else None,
        'backend_episode': int(backend_world.episode) if backend_world is not None else None,
    }


def restore(state, model, optimizer, target_model, memory, scenarios, backend_world=None):
    if not isinstance(state, dict) or CHECKPOINT_FIELDS - state.keys():
        raise ValueError('unsupported or incomplete SARL checkpoint')
    if state.get('schema') != SCHEMA:
        raise ValueError('unsupported or incomplete SARL checkpoint')
    if (state.get('stage') not in ('imitation_data', 'reinforcement_learning')
            or type(state.get('episode')) is not int or state['episode'] < 0
            or type(state.get('streak')) is not int or state['streak'] < 0
            or type(state.get('last_validation_episode')) is not int
            or state['last_validation_episode'] < -1
            or state['last_validation_episode'] > state['episode']
            or 'last_validation_record' not in state):
        raise ValueError('checkpoint is missing validation progress')
    record = state['last_validation_record']
    if ((state['last_validation_episode'] == -1) != (record is None)
            or (record is not None
                and (not isinstance(record, dict)
                     or record.get('episode') != state['last_validation_episode']))
            or (state['streak'] > 0 and record is None)
            or (state['stage'] == 'imitation_data'
                and (state['last_validation_episode'] != -1 or state['streak'] != 0))):
        raise ValueError('checkpoint validation progress is inconsistent')
    if state['memory_capacity'] != memory.capacity or len(state['memory']) > memory.capacity:
        raise ValueError('checkpoint replay capacity mismatch')
    if not 0 <= state['memory_position'] < memory.capacity:
        raise ValueError('invalid checkpoint replay position')
    if set(state['case_counter']) != set(scenarios.env.case_counter):
        raise ValueError('checkpoint scenario counters mismatch')
    if ((state.get('backend_rng') is None) != (backend_world is None)
            or (state.get('backend_episode') is None) != (backend_world is None)):
        raise ValueError('checkpoint backend mismatch')
    if state['stage'] == 'reinforcement_learning' and (target_model is None or state['target_model'] is None):
        raise ValueError('missing checkpoint target model')
    if state['cuda_rng'] is not None:
        if not torch.cuda.is_available() or len(state['cuda_rng']) != torch.cuda.device_count():
            raise ValueError('checkpoint CUDA device count mismatch')
    model.load_state_dict(state['model'], strict=True)
    optimizer.load_state_dict(state['optimizer'])
    if target_model is not None and state['target_model'] is not None:
        target_model.load_state_dict(state['target_model'], strict=True)
    device = next(model.parameters()).device
    memory.memory = [tuple(value.to(device) if torch.is_tensor(value) else value
                           for value in item) for item in state['memory']]
    memory.position = state['memory_position']
    scenarios.env.case_counter = copy.deepcopy(state['case_counter'])
    np.random.set_state(state['numpy_rng'])
    random.setstate(state['python_rng'])
    torch.set_rng_state(state['torch_rng'].cpu())
    if state['cuda_rng'] is not None:
        torch.cuda.set_rng_state_all(state['cuda_rng'])
    if backend_world is not None:
        backend_world.rng.bit_generator.state = copy.deepcopy(state['backend_rng'])
        backend_world.episode = state['backend_episode']
    return (state['stage'], state['episode'], state['streak'],
            state['last_validation_episode'], copy.deepcopy(record))
