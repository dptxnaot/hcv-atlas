"""Tiền xử lý dùng trong benchmark_v4.py.

Bản chuyển nguyên từ v4_prep.py (3_Doi_chieu, 08/12). Tách thành module riêng để các tiến trình con của joblib nạp được theo tên và dùng chung
bộ nhớ đệm trong mỗi tiến trình. Bộ nhớ đệm chỉ tránh fit lại cùng một phép biến đổi trên cùng
một tập dữ liệu (khoá = băm nội dung dữ liệu + kind + ratio); kết quả giống hệt khi không đệm.
"""
import hashlib
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, PowerTransformer
from project_core import FEATURES

_CACHE = {}
_CACHE_MAX = 5000


def _key(X, kind, ratio):
    h = hashlib.sha1(pd.util.hash_pandas_object(X, index=False).to_numpy().tobytes())
    h.update(f'{kind}|{ratio}|{X.shape}|{list(X.columns)}'.encode('utf-8'))
    return h.hexdigest()


class Prep(BaseEstimator, TransformerMixin):
    """Điền trung vị + (StandardScaler | Yeo-Johnson | không biến đổi); tuỳ chọn thêm tỉ số De Ritis AST/ALT.
    Mọi tham số (trung vị, trung bình, lambda Yeo-Johnson) chỉ học từ dữ liệu được fit."""

    def __init__(self, kind='std', ratio=False):
        self.kind = kind
        self.ratio = ratio

    def _frame(self, X):
        X = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X, columns=FEATURES)
        if self.ratio:
            X['DeRitis'] = X['AST'] / X['ALT'].where(X['ALT'] > 0)
        return X

    def _build(self, cols):
        cont = [c for c in cols if c != 'Sex']
        if self.kind == 'none':
            return ColumnTransformer([('imp', SimpleImputer(strategy='median'), cols)])
        tf = StandardScaler() if self.kind == 'std' else PowerTransformer(method='yeo-johnson', standardize=True)
        return ColumnTransformer([
            ('cont', Pipeline([('imp', SimpleImputer(strategy='median')), ('tf', tf)]), cont),
            ('sex', StandardScaler(), ['Sex'])])

    def fit(self, X, y=None):
        X = self._frame(X)
        key = _key(X, self.kind, self.ratio)
        ct = _CACHE.get(key)
        if ct is None:
            ct = self._build(list(X.columns)).fit(X)
            if len(_CACHE) < _CACHE_MAX:
                _CACHE[key] = ct
        self.ct_ = ct          # chỉ dùng để transform (chỉ đọc), dùng chung an toàn
        return self

    def transform(self, X):
        return self.ct_.transform(self._frame(X))
