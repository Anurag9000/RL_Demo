"""Checkpoint compatibility with modern PyTorch's restricted loading."""
import argparse
import hashlib
import inspect
from pathlib import Path
import pickle
import torch


class NamespaceUnpickler(pickle.Unpickler):
    def find_class(self,module,name):
        if (module,name)==('argparse','Namespace'):
            return argparse.Namespace
        raise pickle.UnpicklingError('Unexpected GST configuration class: '+module+'.'+name)


def load_gst_args(path):
    with open(path,'rb') as handle:
        obj=NamespaceUnpickler(handle).load()
    if not isinstance(obj,argparse.Namespace):
        raise ValueError('Expected argparse.Namespace in released GST config')
    return obj


def gst_checkpoint_identity(model_dir):
    """Identify both files that determine the frozen predictor."""
    checkpoint_dir=Path(model_dir)/'checkpoint'
    metadata=checkpoint_dir/'args.pickle'
    args=load_gst_args(metadata)
    weights=checkpoint_dir/f'epoch_{args.num_epochs}.pt'
    def digest(path):
        hasher=hashlib.sha256()
        with path.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024*1024),b''):
                hasher.update(chunk)
        return hasher.hexdigest()
    return {'args_sha256':digest(metadata),'weights_sha256':digest(weights)}


def check_gst_identity(recorded, actual, *, required=False):
    if required:
        import re
        def valid(identity):
            return (isinstance(identity,dict) and set(identity)=={'args_sha256','weights_sha256'}
                    and all(isinstance(value,str) and re.fullmatch(r'[0-9a-f]{64}',value)
                            for value in identity.values()))
        if not valid(recorded) or not valid(actual):
            raise ValueError('Policy-only checkpoints require complete GST predictor identity')
    if recorded is not None and recorded!=actual:
        raise ValueError('GST predictor differs from the training manifest')


def load_weights(path,device,*,gst_metadata=False):
    # The published checkpoints use tensors and primitive metadata.
    # Old PyTorch lacks weights_only; only use repository-trusted weights there.
    kwargs={'weights_only':True} if 'weights_only' in inspect.signature(torch.load).parameters else {}
    if gst_metadata and kwargs and hasattr(torch.serialization,'safe_globals'):
        import numpy as np
        # Released GST training snapshots contain NumPy scalar loss metadata.
        # Scope the allowlist to this call; no unrestricted pickle fallback.
        scalar = np.core.multiarray.scalar if int(np.__version__.split('.')[0])<2 else np._core.multiarray.scalar
        allowed=[scalar,np.dtype,*[type(np.dtype(k)) for k in ('float32','float64','int32','int64','bool')]]
        # PyTorch >=2.6 supports explicit qualified-name aliases for old
        # NumPy paths. The documented NumPy 1.x stack does not need one.
        if scalar.__module__!='numpy.core.multiarray':
            version=tuple(map(int,torch.__version__.split('+')[0].split('.')[:2]))
            if version>=(2,6):
                allowed.append((scalar,'numpy.core.multiarray.scalar'))
            else:
                # PyTorch 2.5 does not support (callable, qualified-name)
                # aliases. Register a narrowly scoped forwarding function
                # rather than changing NumPy globals or disabling safe load.
                def legacy_numpy_scalar(*args):
                    return scalar(*args)
                legacy_numpy_scalar.__name__='scalar'
                legacy_numpy_scalar.__module__='numpy.core.multiarray'
                allowed.append(legacy_numpy_scalar)
        with torch.serialization.safe_globals(allowed):
            return torch.load(path,map_location=device,**kwargs)
    return torch.load(path,map_location=device,**kwargs)
