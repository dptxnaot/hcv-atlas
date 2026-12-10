"""Verify saved data, splits and predictions before interpreting study results."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from project_core import RUNTIME, FEATURES, CLASS_NAMES, load_dataset


def load_verified_study(metadata, runtime=None):
    directory = Path(runtime) if runtime is not None else RUNTIME
    dataset = directory / 'Data/HepatitisCdata.csv'
    if hashlib.sha256(dataset.read_bytes()).hexdigest() != metadata['dataset_sha256']:
        raise ValueError('Dataset checksum differs from the saved study; do not mix data and models')
    raw, X, binary, multi = load_dataset(directory)
    if list(raw.shape) != metadata['raw_dataset_shape'] or metadata['features'] != FEATURES:
        raise ValueError('Dataset shape or feature schema differs from metadata')
    split_path = directory / 'Results/split_indices.json'
    payload = split_path.read_bytes()
    expected_hash = metadata.get('training_provenance', {}).get('split_sha256')
    if expected_hash and hashlib.sha256(payload).hexdigest() != expected_hash:
        raise ValueError('Split checksum differs from the trained models')
    splits = json.loads(payload)
    for prefix, target in [('binary', binary), ('multiclass', multi)]:
        partitions = []
        for suffix in ['train', 'test']:
            key = f'{prefix}_{suffix}'
            values = splits.get(key)
            if (not isinstance(values, list) or not values
                    or any(type(v) is not int for v in values)
                    or len(values) != len(set(values))
                    or min(values) < 0 or max(values) >= len(X)):
                raise ValueError(f'Invalid or duplicate row indices in {key}')
            partitions.append(values)
        train, test = map(set, partitions)
        if train & test or train | test != set(range(len(X))):
            raise ValueError(f'{prefix}: train/test must be disjoint and cover every row')
        expected = train_test_split(np.arange(len(X)), test_size=metadata['test_size'],
                                    stratify=target, random_state=metadata['seed'])
        if any(not np.array_equal(a, b) for a, b in zip(partitions, expected)):
            raise ValueError(f'{prefix}: saved split differs from the declared stratified split and seed')
    return raw, X, binary, multi, splits


def verify_prediction_table(task, frame, X, target, expected_indices, pipeline):
    required = {'source_index', 'y_true', 'y_pred'}
    if not required.issubset(frame.columns) or not frame.columns.is_unique:
        raise ValueError(f'{task}: prediction table has an invalid schema')
    for column in required:
        values = frame[column]
        if not pd.api.types.is_integer_dtype(values.dtype) or pd.api.types.is_bool_dtype(values.dtype):
            raise ValueError(f'{task}: {column} must contain integer values')
    indices = frame.source_index.to_numpy()
    if len(indices) != len(expected_indices) or len(set(indices)) != len(indices) or set(indices) != set(expected_indices):
        raise ValueError(f'{task}: prediction rows do not match the entire saved test partition exactly once')
    expected_true = target.iloc[indices].to_numpy()
    expected_pred = pipeline.predict(X.iloc[indices])
    if not np.array_equal(frame.y_true, expected_true) or not np.array_equal(frame.y_pred, expected_pred):
        raise ValueError(f'{task}: saved labels or predictions differ from the current data and model')
    columns = (['probability_class1'] if task == 'binary' else
               ['probability_' + name.replace(' ', '_') for name in CLASS_NAMES])
    if not set(columns).issubset(frame.columns):
        raise ValueError(f'{task}: missing probability columns')
    values = frame[columns].to_numpy(dtype=float)
    expected = pipeline.predict_proba(X.iloc[indices])
    if task == 'binary':
        expected = expected[:, [1]]
    if not np.isfinite(values).all() or not np.allclose(values, expected, rtol=1e-10, atol=1e-12):
        raise ValueError(f'{task}: saved probabilities differ from the current model')
    return frame
