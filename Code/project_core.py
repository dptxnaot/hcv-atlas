"""Shared schema and inference validation for DA06; no training on app inputs."""
from pathlib import Path
import json, hashlib, platform
from importlib import metadata as importlib_metadata
import numpy as np
import pandas as pd
import joblib

RUNTIME = Path(__file__).resolve().parents[1]
FEATURES = ['Age', 'Sex', 'ALB', 'ALP', 'ALT', 'AST', 'BIL', 'CHE', 'CHOL', 'CREA', 'GGT', 'PROT']
CATEGORY_MAP = {'0=Blood Donor': 0, '0s=suspect Blood Donor': 1,
                '1=Hepatitis': 2, '2=Fibrosis': 3, '3=Cirrhosis': 4}
CLASS_NAMES = ['Blood Donor', 'Suspect Donor', 'Hepatitis', 'Fibrosis', 'Cirrhosis']
DISPLAY_NAMES = ['Người hiến máu', 'Người hiến máu nghi ngờ', 'Hepatitis', 'Fibrosis', 'Cirrhosis']
PRESETS = {
    'Hồ sơ A': {'Age': 35, 'Sex': 1, 'ALB': 42., 'ALP': 65., 'ALT': 22., 'AST': 25., 'BIL': 8.5, 'CHE': 8.2, 'CHOL': 4.5, 'CREA': 78., 'GGT': 20., 'PROT': 72.},
    'Hồ sơ B': {'Age': 45, 'Sex': 1, 'ALB': 38., 'ALP': 85., 'ALT': 160., 'AST': 140., 'BIL': 28., 'CHE': 6.5, 'CHOL': 4., 'CREA': 82., 'GGT': 120., 'PROT': 70.},
    'Hồ sơ C': {'Age': 58, 'Sex': 0, 'ALB': 24., 'ALP': 130., 'ALT': 95., 'AST': 210., 'BIL': 65., 'CHE': 2.8, 'CHOL': 2.9, 'CREA': 115., 'GGT': 260., 'PROT': 58.}}

def load_dataset(runtime=None):
    directory = Path(runtime) if runtime is not None else RUNTIME
    raw = pd.read_csv(directory / 'Data' / 'HepatitisCdata.csv')
    required = {'Category', *FEATURES}
    if not raw.columns.is_unique or not required.issubset(raw.columns):
        raise ValueError('Dataset is missing required columns or contains duplicate columns')
    if not raw.Category.isin(CATEGORY_MAP).all():
        raise ValueError('Category contains unmapped labels')
    if not raw.Sex.isin(['m', 'f']).all():
        raise ValueError('Sex contains unmapped values')
    X = raw[FEATURES].copy()
    X['Sex'] = X['Sex'].map({'m': 1, 'f': 0})
    X = validate_input(X)
    multi = raw.Category.map(CATEGORY_MAP).astype(int)
    binary = (multi != 0).astype(int)
    return raw, X, binary, multi

def validate_input(frame):
    if not isinstance(frame, pd.DataFrame) or len(frame) == 0:
        raise ValueError('Đầu vào phải là DataFrame có ít nhất một hồ sơ')
    if len(frame.columns) != len(FEATURES) or set(frame.columns) != set(FEATURES):
        raise ValueError('Đầu vào phải có đúng 12 đặc trưng, không thiếu hoặc thêm cột')
    # pandas can silently drop the imaginary part or turn True into 1. Reject
    # these values before casting; neither is a recorded numeric measurement.
    converted = {}
    for feature in FEATURES:
        series = frame[feature]
        if (pd.api.types.is_datetime64_any_dtype(series.dtype)
                or pd.api.types.is_timedelta64_dtype(series.dtype)
                or series.map(lambda value: isinstance(value, (bool, np.bool_, complex, np.complexfloating))).any()):
            raise ValueError(f'{feature}: chỉ nhận số thực, không nhận Boolean, số phức hoặc ngày giờ')
        try:
            numeric = pd.to_numeric(series, errors='raise')
            if np.iscomplexobj(numeric):
                raise ValueError('complex values')
            converted[feature] = numeric.astype(float)
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError(f'{feature}: cần số thực hoặc ô xét nghiệm trống') from exc
    out = pd.DataFrame(converted, index=frame.index)
    if np.isinf(out.to_numpy()).any():
        raise ValueError('Đầu vào không được chứa giá trị vô hạn')
    if out['Age'].isna().any() or out['Sex'].isna().any():
        raise ValueError('Tuổi và giới tính không được để trống')
    if not out['Sex'].isin([0, 1]).all():
        raise ValueError('Sex phải bằng 0 hoặc 1')
    if not out['Age'].between(1, 120).all():
        raise ValueError('Tuổi phải trong khoảng 1–120')
    labs = out.drop(columns=['Age', 'Sex'])
    if (labs < 0).any().any():
        raise ValueError('Chỉ số xét nghiệm không được âm')
    # The saved forest converts its input to float32. This is a numerical
    # representation limit, not a physiological or clinical reference range.
    too_large = labs > float(np.finfo(np.float32).max)
    if too_large.any().any():
        position, column = np.argwhere(too_large.to_numpy())[0]
        raise ValueError(f'Hồ sơ {position + 1}, {labs.columns[column]} vượt giới hạn số float32 của mô hình; kiểm tra giá trị và thang đo')
    return out

# Pickled scikit-learn objects are only guaranteed to load in the version that saved them.
# Python or scikit-learn differing at major.minor blocks loading (before deserialization);
# any other difference is returned as a warning for the app to show.
BLOCKING_PACKAGES = ['python', 'scikit-learn']
WARNING_PACKAGES = ['numpy', 'pandas', 'scipy', 'imbalanced-learn']


def runtime_versions():
    found = {'python': platform.python_version()}
    for name in BLOCKING_PACKAGES[1:] + WARNING_PACKAGES:
        try:
            found[name] = importlib_metadata.version(name)
        except importlib_metadata.PackageNotFoundError:
            found[name] = None
    return found


def check_versions(recorded, found=None):
    """Return warnings for minor differences; raise ValueError if Python or scikit-learn major.minor differ."""
    if not isinstance(recorded, dict) or any(not isinstance(recorded.get(k), str) for k in BLOCKING_PACKAGES):
        raise ValueError('Metadata must record the Python and scikit-learn versions used for training')
    found = runtime_versions() if found is None else found
    minor = lambda version: tuple(version.split('.')[:2])
    messages = []
    for name in BLOCKING_PACKAGES + WARNING_PACKAGES:
        saved, current = recorded.get(name), found.get(name)
        if saved is None or saved == current:
            continue
        if name in BLOCKING_PACKAGES and (current is None or minor(saved) != minor(current)):
            raise ValueError(f'Library version differs from training: {name} {saved} saved, {current} installed')
        if name == 'python':
            continue   # same Python major.minor: a patch release (3.12.10 vs 3.12.16) does not affect pickles, no warning
        messages.append(f'{name} {saved} lúc huấn luyện, {current or "chưa cài"} hiện tại')
    return messages


def load_artifacts(models_dir=None):
    directory = Path(models_dir) if models_dir else RUNTIME / 'Models'
    metadata = json.loads((directory / 'model_metadata.json').read_text(encoding='utf-8'))
    if metadata.get('features')!=FEATURES or metadata.get('num_features')!=len(FEATURES):
        raise ValueError('Metadata feature schema does not match application')
    if metadata.get('multiclass_mapping')!=CATEGORY_MAP:
        raise ValueError('Metadata category mapping differs from application')
    hashes=metadata.get('artifact_sha256')
    expected_files={'best_model_binary.pkl','best_model_multiclass.pkl'}
    if not isinstance(hashes,dict) or set(hashes)!=expected_files:
        raise ValueError('Metadata must contain checksums for both models')
    for name,expected in hashes.items():
        if not isinstance(expected,str) or len(expected)!=64 or any(c not in '0123456789abcdef' for c in expected):
            raise ValueError('Invalid model checksum in metadata')
        if hashlib.sha256((directory/name).read_bytes()).hexdigest()!=expected:
            raise ValueError('Model checksum differs from metadata: '+name)
    metadata['runtime_version_warnings'] = check_versions(metadata.get('versions'))
    binary = joblib.load(directory / 'best_model_binary.pkl')
    multi = joblib.load(directory / 'best_model_multiclass.pkl')
    for artifact in [binary, multi]:
        if artifact['feature_names'] != FEATURES or 'pipeline' not in artifact:
            raise ValueError('Artifact schema does not match application')
        if artifact.get('run_id') != metadata['run_id']:
            raise ValueError('Model and metadata run IDs differ')
        if artifact['pipeline'].n_features_in_!=len(FEATURES):
            raise ValueError('Fitted pipeline feature count differs')
        if list(artifact['pipeline'].feature_names_in_) != FEATURES:
            raise ValueError('Fitted pipeline feature order differs from application')
    if list(binary['pipeline'].classes_)!=[0,1] or list(multi['pipeline'].classes_)!=list(range(5)):
        raise ValueError('Fitted class labels differ from application mapping')
    if binary['class_names']!=['Blood Donor','Other categories'] or multi['class_names']!=DISPLAY_NAMES:
        raise ValueError('Artifact display labels differ from application mapping')
    if classifier_parts(binary['pipeline'])['threshold'] != metadata.get('decision_threshold'):
        raise ValueError('Binary decision threshold differs from metadata')
    return binary, multi, metadata

def classifier_parts(pipeline):
    """Unwrap the last pipeline step: decision threshold (or None), calibrator (or None) and base classifier.

    The binary model is FixedThresholdClassifier(CalibratedClassifierCV(SVC, ensemble=False)); with
    ensemble=False the single calibrated pair holds the SVC fitted on the whole training set.
    """
    clf = pipeline.steps[-1][1]
    threshold = float(clf.threshold) if type(clf).__name__ == 'FixedThresholdClassifier' else None
    inner = clf.estimator_ if threshold is not None else clf
    calibrated = inner if type(inner).__name__ == 'CalibratedClassifierCV' else None
    base = calibrated.calibrated_classifiers_[0].estimator if calibrated is not None else inner
    return {'threshold': threshold, 'calibrated': calibrated, 'base': base}

def predict_records(frame, binary, multi):
    X = validate_input(frame)
    result = {'binary': binary['pipeline'].predict(X),
            'binary_probability': binary['pipeline'].predict_proba(X),
            'multiclass': multi['pipeline'].predict(X),
            'multiclass_probability': multi['pipeline'].predict_proba(X)}
    for key, width in [('binary_probability', 2), ('multiclass_probability', 5)]:
        values = np.asarray(result[key])
        if (values.shape != (len(X), width) or not np.isfinite(values).all()
                or (values < 0).any() or (values > 1).any()
                or not np.allclose(values.sum(axis=1), 1, atol=1e-7, rtol=0)):
            raise ValueError('Đầu ra xác suất không hợp lệ; cần kiểm tra bộ mô hình trước khi dự đoán tiếp')
    return result
