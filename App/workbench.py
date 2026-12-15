"""Presentation-independent prediction snapshots and strict CSV import/export."""
from io import StringIO
from pathlib import Path
import csv
import hashlib
import json
import sys

import numpy as np
import pandas as pd

# Resolve the sibling module when this file is opened/run directly as well as
# when Streamlit or the test suites import it from a different working folder.
CODE_DIR = Path(__file__).resolve().parents[1] / 'Code'
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))
from project_core import FEATURES, CATEGORY_MAP, DISPLAY_NAMES, predict_records, validate_input

APP_VERSION = '3.0'
MAX_ROWS = 1000
# Extra columns allowed only in the original HCV file layout (UCI/Kaggle): unnamed ID and Category.
SOURCE_EXTRA_COLUMNS = {'', 'Unnamed: 0', 'ID', 'Category'}
MAX_BYTES = 2 * 1024 * 1024
DISCLAIMER = 'Dự đoán nhãn dữ liệu nghiên cứu; không phải chẩn đoán hoặc điều kiện hiến máu.'
LAB_NAMES = {
    'ALB': 'Albumin', 'ALP': 'Alkaline phosphatase', 'ALT': 'Alanine aminotransferase',
    'AST': 'Aspartate aminotransferase', 'BIL': 'Bilirubin', 'CHE': 'Cholinesterase',
    'CHOL': 'Cholesterol', 'CREA': 'Creatinine', 'GGT': 'Gamma-glutamyl transferase',
    'PROT': 'Protein toàn phần',
}


def parse_csv(data):
    """Reject ambiguous headers before pandas can rename duplicate columns."""
    if not isinstance(data, bytes):
        raise ValueError('Nội dung CSV phải là dữ liệu UTF-8 đọc từ file.')
    if not data or len(data) > MAX_BYTES:
        raise ValueError('CSV phải có nội dung và không vượt quá 2 MB.')
    try:
        text = data.decode('utf-8-sig')
        if '\x00' in text:
            raise ValueError('CSV chứa ký tự NUL không hợp lệ; xuất lại file CSV UTF-8.')
        header = next(csv.reader(StringIO(text)))
    except (UnicodeError, StopIteration, csv.Error) as exc:
        raise ValueError('Dùng CSV mã hóa UTF-8, dấu phẩy phân cách cột.') from exc
    if len(header) != len(FEATURES) or set(header) != set(FEATURES):
        raise ValueError('CSV cần đúng 12 cột, không trùng tên: ' + ', '.join(FEATURES))
    try:
        for line, row in enumerate(csv.reader(StringIO(text)), start=1):
            if row and len(row) != len(FEATURES):
                raise ValueError(f'Dòng CSV {line} không có đúng 12 cột.')
    except csv.Error as exc:
        raise ValueError('Cấu trúc dòng CSV không hợp lệ.') from exc
    try:
        frame = pd.read_csv(StringIO(text), nrows=MAX_ROWS + 1)
    except (pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise ValueError('Không đọc được CSV. Kiểm tra dấu phẩy và số cột mỗi dòng.') from exc
    if len(frame) > MAX_ROWS:
        raise ValueError(f'Mỗi lần xử lý tối đa {MAX_ROWS} hồ sơ.')
    try:
        return validate_input(frame)
    except (ValueError, TypeError) as exc:
        raise ValueError('CSV không hợp lệ: ' + str(exc)) from exc


def parse_upload(data):
    """Accept the strict 12-column template or the original HCV file layout.

    The original layout (UCI/Kaggle) has an unnamed ID column, Category and Sex as m/f.
    ID is dropped, Sex is mapped m->1, f->0, and Category is returned separately so it
    can be shown next to predictions; it never reaches the models.
    Returns (features, source_labels_or_None).
    """
    if not isinstance(data, bytes) or not data or len(data) > MAX_BYTES:
        return parse_csv(data), None
    try:
        text = data.decode('utf-8-sig')
        header = next(csv.reader(StringIO(text)))
    except (UnicodeError, StopIteration, csv.Error):
        return parse_csv(data), None
    extra = set(header) - set(FEATURES)
    if (set(header) == set(FEATURES) or len(header) != len(set(header))
            or not set(FEATURES) <= set(header) or not extra <= SOURCE_EXTRA_COLUMNS):
        return parse_csv(data), None
    if '\x00' in text:
        raise ValueError('CSV chứa ký tự NUL không hợp lệ; xuất lại file CSV UTF-8.')
    try:
        frame = pd.read_csv(StringIO(text), dtype={'Sex': str, 'Category': str}, nrows=MAX_ROWS + 1)
    except (pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise ValueError('Không đọc được CSV. Kiểm tra dấu phẩy và số cột mỗi dòng.') from exc
    if len(frame) > MAX_ROWS:
        raise ValueError(f'Mỗi lần xử lý tối đa {MAX_ROWS} hồ sơ.')
    labels = None
    if 'Category' in frame.columns:
        category = frame['Category'].str.strip()
        if category.isna().any() or not category.isin(list(CATEGORY_MAP)).all():
            raise ValueError('Cột Category chỉ nhận đúng 5 nhãn gốc: ' + ', '.join(CATEGORY_MAP))
        labels = category.reset_index(drop=True)
    sex = frame['Sex'].str.strip().str.lower().map({'m': '1', 'f': '0', '1': '1', '0': '0', '1.0': '1', '0.0': '0'})
    if sex.isna().any():
        raise ValueError('Sex chỉ nhận m/f (file gốc) hoặc 1/0.')
    frame['Sex'] = sex
    return parse_csv(frame[FEATURES].to_csv(index=False).encode('utf-8')), labels


def input_flags(frame, meta):
    ranges = meta['input_observed_ranges']
    missing = frame.isna().sum(axis=1).astype(int).tolist()
    outside = [
        [f for f in FEATURES if pd.notna(row[f]) and
         not ranges[f]['min'] <= row[f] <= ranges[f]['max']]
        for _, row in frame.iterrows()
    ]
    return missing, outside


def prediction_table(frame, binary, multi, meta):
    """One batch call through exactly the same fitted pipelines as single inference."""
    frame = validate_input(frame)
    pred = predict_records(frame, binary, multi)
    missing, outside = input_flags(frame, meta)
    result = frame.reset_index(drop=True).copy()
    result.insert(0, 'row_number', range(1, len(frame) + 1))
    result['binary_label'] = pred['binary'].astype(int)
    result['binary_name'] = np.where(pred['binary'] == 0, 'Blood Donor', 'Other categories')
    result['binary_other_probability'] = pred['binary_probability'][:, 1]
    result['multiclass_label'] = pred['multiclass'].astype(int)
    result['multiclass_name'] = [DISPLAY_NAMES[int(i)] for i in pred['multiclass']]
    for i in range(5):
        result[f'multiclass_probability_{i}'] = pred['multiclass_probability'][:, i]
    result['models_disagree'] = pred['binary'] != (pred['multiclass'] != 0).astype(int)
    result['missing_lab_count'] = missing
    result['outside_observed_features'] = [', '.join(x) for x in outside]
    result['run_id'] = meta['run_id']
    return result


def make_snapshot(values, binary, multi, meta, profile):
    frame = validate_input(pd.DataFrame([values]))
    row = prediction_table(frame, binary, multi, meta).iloc[0]
    inputs = {f: None if pd.isna(frame.iloc[0][f]) else float(frame.iloc[0][f]) for f in FEATURES}
    return {
        'app_version': APP_VERSION, 'profile': profile, 'run_id': meta['run_id'],
        'artifact_sha256': meta['artifact_sha256'], 'input': inputs,
        'binary': int(row.binary_label), 'multiclass': int(row.multiclass_label),
        'probability': [1-float(row.binary_other_probability), float(row.binary_other_probability)],
        'multiclass_probability': [float(row[f'multiclass_probability_{i}']) for i in range(5)],
        'disagreement': bool(row.models_disagree), 'missing_features': [f for f,v in inputs.items() if v is None],
        'outside_observed_features': row.outside_observed_features,
        'decision_rule': meta['decision_rule'], 'disclaimer': DISCLAIMER,
    }


def snapshot_json(snapshot):
    return json.dumps(snapshot, ensure_ascii=False, indent=2, allow_nan=False)


def source_fingerprint(data):
    return hashlib.sha256(data).hexdigest()
