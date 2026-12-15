"""DA06 v4 - Bước 1/2: so sánh 10 họ thuật toán bằng nested CV, chỉ trên tập TRAIN (không nạp test).

Giao thức chốt trước khi chạy: Results/benchmark_v4/GIAO_THUC.md (SHA-256 ghi vào ket_luan.json).
Chạy (khoảng 1,5 giờ trên máy 12 luồng):
    python -X utf8 Code/benchmark_v4.py                                  # ghi vào Results/benchmark_v4/
    python -X utf8 Code/benchmark_v4.py --output-dir <thư mục>           # chạy lại để đối chiếu
    python -X utf8 Code/benchmark_v4.py --checkpoint-dir <thư mục>       # có điểm dừng, chạy tiếp được
    python -X utf8 Code/benchmark_v4.py --smoke                          # chạy thử nhanh để kiểm tra mã
Mã này là bản chuyển nguyên từ thu_nghiem_v4.py (3_Doi_chieu, 08/12); chỉ đổi đường dẫn, tên module và
tham số dòng lệnh, không đổi thuật toán, lưới, seed hay luật chọn. Bước 2 là Code/train_models.py.
"""
from pathlib import Path
import argparse, hashlib, json, platform, sys, time, warnings
import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent          # Code/
KT = HERE.parent                                 # thư mục kỹ thuật
BENCH = KT / 'Results' / 'benchmark_v4'          # giao thức và kết quả đã chốt
sys.path.insert(0, str(HERE))                    # để tiến trình con nạp được benchmark_prep theo tên

import joblib, sklearn, imblearn
from sklearn.base import clone
from sklearn.model_selection import (StratifiedKFold, RepeatedStratifiedKFold, GridSearchCV,
                                     TunedThresholdClassifierCV)
from sklearn.metrics import (make_scorer, fbeta_score, f1_score, precision_score, recall_score, accuracy_score,
                             balanced_accuracy_score, roc_auc_score, average_precision_score, brier_score_loss,
                             confusion_matrix)
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.ensemble import (RandomForestClassifier, BaggingClassifier, AdaBoostClassifier,
                              GradientBoostingClassifier, VotingClassifier)
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import RandomOverSampler

from project_core import load_dataset
from benchmark_prep import Prep    # tiền xử lý có bộ nhớ đệm, kết quả giống hệt khi không đệm
import benchmark_v3_reference as v3   # quy trình v3 cũ: bản sao nguyên lưới/pipeline của train_models.py 07/12

warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', message='.*least populated class.*')
# Sai lệch có ghi lại so với GIAO_THUC.md (08/12, sau lần chạy 1): ở bài 5 lớp, vài cấu hình AdaBoost báo lỗi
# "worse than random" khi fit. Cấu hình lỗi nhận điểm NaN (xếp cuối) thay vì làm dừng cả lượt chạy;
# số lần fit lỗi được ghi vào cột n_fit_failed. Bài nhị phân không có fit lỗi nào (đã chạy xong với 'raise').
from sklearn.exceptions import FitFailedWarning
warnings.filterwarnings('ignore', category=FitFailedWarning)
ERROR_SCORE = np.nan
SEED = 42
OUTER_SEED = 20261208
LABELS5 = [0, 1, 2, 3, 4]
SHORT5 = ['BloodDonor', 'Suspect', 'Hepatitis', 'Fibrosis', 'Cirrhosis']
F2 = make_scorer(fbeta_score, beta=2, zero_division=0)
PRIMARY = {'binary': ('f2', F2), 'multi': ('macro_f1', 'f1_macro')}
ORDER = ['Gaussian Naive Bayes', 'Logistic Regression', 'K-Nearest Neighbors', 'Decision Tree',
         'Support Vector Machine', 'Bagging (Decision Tree)', 'Random Forest', 'AdaBoost',
         'Gradient Boosting', 'Soft Voting (LR+SVM+RF)']
TUNED = ' + ngưỡng F2'
METRICS = {'binary': ['f2', 'recall', 'precision', 'f1', 'specificity', 'balanced_accuracy', 'accuracy',
                      'roc_auc', 'average_precision', 'brier', 'threshold'],
           'multi': ['macro_f1', 'balanced_accuracy', 'accuracy', 'weighted_f1']
                    + ['recall_' + s for s in SHORT5]}


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


# ----------------------------------------------------------------------------- pipeline
def make_pipe(clf, kind='std', ratio=False):
    return ImbPipeline([('prep', Prep(kind, ratio)), ('ros', 'passthrough'), ('clf', clf)])


def voting():
    return VotingClassifier([
        ('lr', LogisticRegression(C=1.0, class_weight='balanced', max_iter=5000, random_state=SEED)),
        ('svm', CalibratedClassifierCV(SVC(C=1.0, gamma='scale', class_weight='balanced', random_state=SEED),
                                       method='sigmoid', cv=3, ensemble=False)),
        ('rf', RandomForestClassifier(n_estimators=300, class_weight='balanced_subsample',
                                      random_state=SEED, n_jobs=1))], voting='soft')


def shrink(g):
    if isinstance(g, list):
        return [shrink(d) for d in g]
    return {k: v[:1] for k, v in g.items()}


def families(task, ratio=False, smoke=False):
    k = 2 if task == 'binary' else 5
    P, R = ['std', 'yj'], [ratio]
    ROS = ['passthrough', RandomOverSampler(random_state=SEED)]
    fam = {
        'Gaussian Naive Bayes': (make_pipe(GaussianNB()), {
            'prep__kind': P, 'prep__ratio': R, 'clf__var_smoothing': [1e-9, 1e-6, 1e-3, 1e-1],
            'clf__priors': [None, [1.0 / k] * k]}),
        'Logistic Regression': (make_pipe(LogisticRegression(max_iter=5000, random_state=SEED)), {
            'prep__kind': P, 'prep__ratio': R, 'clf__C': [0.001, 0.01, 0.1, 0.3, 1, 3, 10, 30, 100],
            'clf__class_weight': [None, 'balanced']}),
        'K-Nearest Neighbors': (make_pipe(KNeighborsClassifier()), {
            'prep__kind': P, 'prep__ratio': R, 'ros': ROS, 'clf__n_neighbors': [1, 3, 5, 7, 9, 11, 15, 21, 31],
            'clf__weights': ['uniform', 'distance']}),
        'Decision Tree': (make_pipe(DecisionTreeClassifier(random_state=SEED), 'none'), {
            'prep__ratio': R, 'clf__max_depth': [2, 3, 4, 5, 6, 8, None], 'clf__min_samples_leaf': [1, 2, 4, 8],
            'clf__criterion': ['gini', 'entropy'], 'clf__class_weight': [None, 'balanced']}),
        'Support Vector Machine': (make_pipe(SVC(random_state=SEED)), [
            {'prep__kind': P, 'prep__ratio': R, 'clf__kernel': ['rbf'], 'clf__C': [0.03, 0.1, 0.3, 1, 3, 10, 30, 100],
             'clf__gamma': ['scale', 0.003, 0.01, 0.03, 0.1, 0.3], 'clf__class_weight': [None, 'balanced']},
            {'prep__kind': P, 'prep__ratio': R, 'clf__kernel': ['linear'], 'clf__C': [0.001, 0.01, 0.1, 1, 10],
             'clf__class_weight': [None, 'balanced']}]),
        'Bagging (Decision Tree)': (make_pipe(BaggingClassifier(estimator=DecisionTreeClassifier(random_state=SEED),
                                                                n_estimators=200, random_state=SEED, n_jobs=1), 'none'), {
            'prep__ratio': R, 'clf__max_samples': [0.6, 1.0], 'clf__estimator__min_samples_leaf': [1, 3],
            'clf__estimator__class_weight': [None, 'balanced']}),
        'Random Forest': (make_pipe(RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=1), 'none'), {
            'prep__ratio': R, 'clf__max_features': ['sqrt', 0.5], 'clf__min_samples_leaf': [1, 3, 5],
            'clf__max_depth': [None, 6], 'clf__class_weight': [None, 'balanced', 'balanced_subsample']}),
        'AdaBoost': (make_pipe(AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=1, random_state=SEED),
                                                  random_state=SEED), 'none'), {
            'prep__ratio': R, 'clf__n_estimators': [50, 150, 400], 'clf__learning_rate': [0.05, 0.2, 1.0],
            'clf__estimator__max_depth': [1, 2, 3], 'clf__estimator__class_weight': [None, 'balanced']}),
        'Gradient Boosting': (make_pipe(GradientBoostingClassifier(random_state=SEED), 'none'), {
            'prep__ratio': R, 'ros': ROS, 'clf__n_estimators': [100, 300], 'clf__learning_rate': [0.03, 0.1],
            'clf__max_depth': [2, 3], 'clf__subsample': [0.7, 1.0]}),
        'Soft Voting (LR+SVM+RF)': (make_pipe(voting()), {'prep__kind': P, 'prep__ratio': R}),
    }
    if smoke:
        fam = {n: (p, shrink(g)) for n, (p, g) in fam.items()}
    return fam


def n_configs(grid):
    grids = grid if isinstance(grid, list) else [grid]
    return int(sum(np.prod([len(v) for v in g.values()]) for g in grids))


# ----------------------------------------------------------------------------- độ đo
def continuous_score(est, X):
    """Xác suất lớp dương nếu mô hình có predict_proba, nếu không thì decision_function."""
    if hasattr(est, 'predict_proba'):
        return est.predict_proba(X)[:, 1], True
    return est.decision_function(X), False


def bin_metrics(y, pred, score=None, proba=None):
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y, pred, labels=[0, 1]).ravel())
    m = {'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
         'f2': fbeta_score(y, pred, beta=2, zero_division=0), 'f1': f1_score(y, pred, zero_division=0),
         'recall': recall_score(y, pred, zero_division=0), 'precision': precision_score(y, pred, zero_division=0),
         'specificity': tn / (tn + fp) if tn + fp else np.nan,
         'balanced_accuracy': balanced_accuracy_score(y, pred), 'accuracy': accuracy_score(y, pred)}
    if score is not None and len(np.unique(y)) == 2:
        m['roc_auc'] = roc_auc_score(y, score)
        m['average_precision'] = average_precision_score(y, score)
    if proba is not None:
        m['brier'] = brier_score_loss(y, proba)
    return m


def multi_metrics(y, pred):
    rec = recall_score(y, pred, labels=LABELS5, average=None, zero_division=0)
    m = {'macro_f1': f1_score(y, pred, labels=LABELS5, average='macro', zero_division=0),
         'balanced_accuracy': balanced_accuracy_score(y, pred), 'accuracy': accuracy_score(y, pred),
         'weighted_f1': f1_score(y, pred, labels=LABELS5, average='weighted', zero_division=0)}
    m.update({'recall_' + s: float(r) for s, r in zip(SHORT5, rec)})
    return m


def pooled_primary(task, y, pred):
    if task == 'binary':
        return fbeta_score(y, pred, beta=2, zero_division=0)
    return f1_score(y, pred, labels=LABELS5, average='macro', zero_division=0)


def corrected_t(a, b, ratio=0.25):
    """t-test lặp k-fold có hiệu chỉnh Nadeau-Bengio (2003): phương sai x (1/J + n_test/n_train)."""
    d = np.asarray(a, float) - np.asarray(b, float)
    J = len(d)
    s2 = d.var(ddof=1)
    if s2 == 0:
        return (0.0, 1.0) if d.mean() == 0 else (float(np.sign(d.mean()) * np.inf), 0.0)
    t = d.mean() / np.sqrt((1.0 / J + ratio) * s2)
    return float(t), float(2 * stats.t.sf(abs(t), J - 1))


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if o is None or isinstance(o, (str, int, bool)):
        return o
    return str(o)


def save_json(path, data):
    Path(path).write_text(json.dumps(clean(data), ensure_ascii=False, indent=2), encoding='utf-8')


# ----------------------------------------------------------------------------- nested CV
def _slug(s):
    return ''.join(ch if ch.isalnum() else '_' for ch in s).strip('_')


def _save_ckpt(path, payload):
    """Lưu điểm dừng an toàn: ghi file tạm rồi đổi tên (không để lại file dở dang)."""
    if path is None:
        return
    tmp = path.with_suffix('.tmp')
    joblib.dump(payload, tmp)
    tmp.replace(path)


class Recorder:
    def __init__(self, task, y):
        self.task, self.y, self.rows, self.oof, self.entries = task, y, [], {}, []

    def add(self, cand, kind, fid, rep, te, metrics, pred, extra=None):
        self.entries.append((cand, kind, fid, rep, te, metrics, pred, extra))
        row = {'task': self.task, 'candidate': cand, 'kind': kind, 'fold': fid, 'repeat': rep, 'n_test': len(te)}
        row.update(metrics)
        row.update(extra or {})
        self.rows.append(row)
        key = (cand, rep)
        if key not in self.oof:
            self.oof[key] = np.full(len(self.y), -1)
        self.oof[key][te] = pred


def evaluate(task, est, Xtr, ytr, Xte, yte, calibrate_if_no_proba=True):
    pred = est.predict(Xte)
    if task == 'multi':
        return multi_metrics(yte, pred), pred
    score, is_proba = continuous_score(est, Xte)
    proba = score if is_proba else None
    if proba is None and calibrate_if_no_proba:      # SVM: xác suất Platt qua CalibratedClassifierCV
        base = est.estimator if isinstance(est, TunedThresholdClassifierCV) else est
        cal = CalibratedClassifierCV(clone(base), method='sigmoid', cv=5, ensemble=False).fit(Xtr, ytr)
        proba = cal.predict_proba(Xte)[:, 1]
    return bin_metrics(yte, pred, score, proba), pred


def n_failed(gs):
    """Số lần fit lỗi (điểm NaN) trong toàn bộ lưới của một GridSearchCV."""
    cols = [c for c in gs.cv_results_ if c.startswith('split') and c.endswith('_test_score')]
    return int(sum(np.isnan(gs.cv_results_[c]).sum() for c in cols))


def nested(task, X, y, outer, fams, references=True, tune=True, tag='', ckpt=None):
    _, scorer = PRIMARY[task]
    rec = Recorder(task, y)
    for fid, (tr, te) in enumerate(outer):
        path = None if ckpt is None else ckpt / f'nested_{task}_{_slug(tag) or "chinh"}_fold{fid}.joblib'
        if path is not None and path.exists():
            for e in joblib.load(path):
                rec.add(*e)
            log(task, 'fold', fid + 1, '/', len(outer), tag, '-> khôi phục từ điểm dừng')
            continue
        start = len(rec.entries)
        rep = fid // 5
        Xtr, Xte, ytr, yte = X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te]
        inner = StratifiedKFold(5, shuffle=True, random_state=SEED + fid)
        inner_best = {}
        for fam, (pipe, grid) in fams.items():
            t0 = time.time()
            gs = GridSearchCV(pipe, grid, scoring=scorer, cv=inner, n_jobs=-1, error_score=ERROR_SCORE).fit(Xtr, ytr)
            best = gs.best_estimator_
            m, pred = evaluate(task, best, Xtr, ytr, Xte, yte)
            extra = {'inner_best': gs.best_score_, 'params': json.dumps(clean(gs.best_params_), ensure_ascii=False),
                     'seconds': round(time.time() - t0, 1), 'n_fit_failed': n_failed(gs)}
            rec.add(fam + tag, 'candidate', fid, rep, te, m, pred, extra)
            inner_best[fam] = (gs.best_score_, m, pred, extra)
            if task == 'binary' and tune:
                tuned = TunedThresholdClassifierCV(clone(best), scoring=F2, n_jobs=-1,
                                                   cv=StratifiedKFold(5, shuffle=True, random_state=SEED + 100 + fid))
                tuned.fit(Xtr, ytr)
                mt, pt = evaluate(task, tuned, Xtr, ytr, Xte, yte, calibrate_if_no_proba=False)
                mt['threshold'] = float(tuned.best_threshold_)
                if 'brier' in m:
                    mt['brier'] = m['brier']                # ngưỡng không làm đổi xác suất
                rec.add(fam + TUNED + tag, 'candidate', fid, rep, te, mt, pt, dict(extra))
            log(task, 'fold', fid + 1, '/', len(outer), fam + tag, PRIMARY[task][0], round(m[PRIMARY[task][0]], 4),
                f'({extra["seconds"]}s)')
        if not references:
            _save_ckpt(path, rec.entries[start:])
            continue
        # Quy trình v4: chọn họ có điểm inner cao nhất (hoà -> thứ tự đơn giản)
        chosen = max(inner_best, key=lambda f: (round(inner_best[f][0], 12), -ORDER.index(f)))
        _, m, pred, extra = inner_best[chosen]
        rec.add('Quy trình v4 (chọn họ trong inner CV)', 'reference', fid, rep, te, m, pred,
                {**extra, 'chosen_family': chosen})
        if task == 'binary' and tune:
            row = next(r for r in reversed(rec.rows) if r['candidate'] == chosen + TUNED and r['fold'] == fid)
            pt = rec.oof[(chosen + TUNED, rep)][te]
            mt = {k: row[k] for k in METRICS['binary'] + ['tp', 'fp', 'fn', 'tn'] if k in row}
            rec.add('Quy trình v4 + ngưỡng F2', 'reference', fid, rep, te, mt, pt, {'chosen_family': chosen})
        # Quy trình v3: y nguyên lưới/pipeline của train_models.py, chọn họ trong inner CV như bản chính
        best_s, best_est, best_f = -np.inf, None, None
        for fam, (clf, grid) in v3.family_specs().items():
            gs = GridSearchCV(v3.make_pipeline(fam, clf), grid, scoring=scorer, cv=inner, n_jobs=-1,
                              error_score='raise').fit(Xtr, ytr)
            if gs.best_score_ > best_s:
                best_s, best_est, best_f = gs.best_score_, gs.best_estimator_, fam
        m, pred = evaluate(task, best_est, Xtr, ytr, Xte, yte)
        rec.add('Quy trình v3 (bản chính hiện tại)', 'reference', fid, rep, te, m, pred,
                {'inner_best': best_s, 'chosen_family': best_f})
        # Mốc tối thiểu
        dummies = {'Dummy: đoán lớp đông nhất': DummyClassifier(strategy='most_frequent')}
        if task == 'binary':
            dummies['Dummy: luôn đoán có bệnh'] = DummyClassifier(strategy='constant', constant=1)
        for name, d in dummies.items():
            est = make_pipe(d, 'none').fit(Xtr, ytr)
            m, pred = evaluate(task, est, Xtr, ytr, Xte, yte)
            rec.add(name, 'reference', fid, rep, te, m, pred)
        log(task, 'fold', fid + 1, 'v4 chọn', chosen, '| v3 chọn', best_f)
        _save_ckpt(path, rec.entries[start:])
    return rec


def summarize(task, rec):
    df = pd.DataFrame(rec.rows)
    p = PRIMARY[task][0]
    metrics = [c for c in METRICS[task] if c in df.columns]
    agg = df.groupby('candidate', sort=False)[metrics].agg(['mean', 'std'])
    agg.columns = [f'{a}_{b}' for a, b in agg.columns]
    agg['kind'] = df.groupby('candidate', sort=False)['kind'].first()
    agg['n_folds'] = df.groupby('candidate', sort=False)['fold'].nunique()
    pooled = {}
    for (cand, rep), pred in rec.oof.items():
        mask = pred >= 0
        pooled.setdefault(cand, []).append(pooled_primary(task, rec.y.to_numpy()[mask], pred[mask]))
    agg[f'{p}_pooled'] = pd.Series({c: float(np.mean(v)) for c, v in pooled.items()})
    cands = agg[agg['kind'] == 'candidate'].copy()
    cands['_order'] = [ORDER.index(c.replace(TUNED, '').split(' + De Ritis')[0]) for c in cands.index]
    cands['_tuned'] = [int(TUNED in c) for c in cands.index]
    # Quy tắc 1-2 của GIAO_THUC.md: trung bình cao nhất; các ứng viên chênh < 0,001 coi là hoà ->
    # SD nhỏ hơn, rồi mô hình đơn giản hơn, rồi ngưỡng mặc định trước ngưỡng tối ưu.
    near = cands[cands[f'{p}_mean'] >= cands[f'{p}_mean'].max() - 0.001]
    winner = near.sort_values([f'{p}_std', '_order', '_tuned']).index[0]
    piv = df.pivot_table(index='fold', columns='candidate', values=p)
    tp = {c: corrected_t(piv[winner], piv[c]) if c != winner else (np.nan, np.nan) for c in agg.index}
    agg['t_vs_winner'] = pd.Series({c: v[0] for c, v in tp.items()})
    agg['p_vs_winner'] = pd.Series({c: v[1] for c, v in tp.items()})
    agg['folds_won_vs_winner'] = pd.Series({c: int((piv[c] > piv[winner]).sum()) for c in agg.index})
    agg = agg.sort_values(f'{p}_mean', ascending=False)
    return agg, winner, df


# ----------------------------------------------------------------------------- chọn siêu tham số trên toàn train
def boundary_flags(grid, best_params):
    grids = grid if isinstance(grid, list) else [grid]
    g = next((g for g in grids if all(k in g and best_params[k] in g[k] for k in best_params)), grids[0])
    flags = []
    for k, v in best_params.items():
        vals = [x for x in g.get(k, []) if isinstance(x, (int, float)) and not isinstance(x, bool)]
        if len(vals) >= 3 and isinstance(v, (int, float)) and not isinstance(v, bool):
            if v == min(vals):
                flags.append(f'{k}=min({v})')
            elif v == max(vals):
                flags.append(f'{k}=max({v})')
    return flags


def flat_search(task, X, y, fams, out, n_repeats, ckpt=None):
    _, scorer = PRIMARY[task]
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=n_repeats, random_state=SEED)
    rows, fitted = [], {}
    for fam, (pipe, grid) in fams.items():
        path = None if ckpt is None else ckpt / f'flat_{task}_{_slug(fam)}.joblib'
        if path is not None and path.exists():
            row, params = joblib.load(path)
            rows.append(row)
            fitted[fam] = params
            log('flat', task, fam, '-> khôi phục từ điểm dừng')
            continue
        t0 = time.time()
        gs = GridSearchCV(pipe, grid, scoring=scorer, cv=cv, n_jobs=-1, error_score=ERROR_SCORE, refit=False).fit(X, y)
        res = pd.DataFrame(gs.cv_results_)
        i = gs.best_index_
        params = gs.cv_results_['params'][i]
        rows.append({'family': fam, 'n_configs': n_configs(grid), 'flat_mean': res.loc[i, 'mean_test_score'],
                     'flat_std': res.loc[i, 'std_test_score'],
                     'params': json.dumps(clean(params), ensure_ascii=False),
                     'boundary': '; '.join(boundary_flags(grid, params)), 'seconds': round(time.time() - t0, 1),
                     'n_fit_failed': n_failed(gs)})
        fitted[fam] = params
        keep = [c for c in res.columns if c.startswith('param_') or c in ('mean_test_score', 'std_test_score', 'rank_test_score')]
        res[keep].astype({c: str for c in keep if c.startswith('param_')}).to_csv(
            out / f'flat_grid_{task}_{fam.split(" (")[0].replace(" ", "_")}.csv', index=False)
        log('flat', task, fam, round(rows[-1]['flat_mean'], 4), '±', round(rows[-1]['flat_std'], 4), rows[-1]['boundary'])
        _save_ckpt(path, (rows[-1], params))
    return pd.DataFrame(rows).sort_values('flat_mean', ascending=False), fitted


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--output-dir', type=Path, help='mặc định Results/benchmark_v4 (smoke: Results/benchmark_v4_smoke)')
    ap.add_argument('--checkpoint-dir', type=Path, help='lưu điểm dừng để chạy tiếp; mặc định không lưu')
    args = ap.parse_args()
    out = args.output_dir or (KT / 'Results' / 'benchmark_v4_smoke' if args.smoke else BENCH)
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    protocol_sha = hashlib.sha256((BENCH / 'GIAO_THUC.md').read_bytes()).hexdigest()
    raw, X, yb, ym = load_dataset(KT)
    split = json.loads((KT / 'Results' / 'split_indices.json').read_text(encoding='utf-8'))
    data = {'binary': (X.iloc[split['binary_train']].reset_index(drop=True), yb.iloc[split['binary_train']].reset_index(drop=True)),
            'multi': (X.iloc[split['multiclass_train']].reset_index(drop=True), ym.iloc[split['multiclass_train']].reset_index(drop=True))}
    # Bảo đảm không có dòng test nào lọt vào dữ liệu thử nghiệm
    assert not set(split['binary_train']) & set(split['binary_test'])
    assert not set(split['multiclass_train']) & set(split['multiclass_test'])
    info = {'protocol_sha256': protocol_sha, 'smoke': args.smoke,
            'data_sha256': hashlib.sha256((KT / 'Data' / 'HepatitisCdata.csv').read_bytes()).hexdigest(),
            'n_train': {t: int(len(v[1])) for t, v in data.items()},
            'class_counts_train': {t: v[1].value_counts().sort_index().to_dict() for t, v in data.items()},
            'test_rows_used_in_experiment': 0,
            'versions': {'python': platform.python_version(), 'scikit-learn': sklearn.__version__,
                         'imbalanced-learn': imblearn.__version__, 'numpy': np.__version__, 'pandas': pd.__version__},
            'outer': '5-fold x 2 repeats, seed 20261208', 'inner': '5-fold, seed 42+fold', 'flat': '5-fold x 5 repeats, seed 42'}
    # Điểm dừng chỉ dùng lại khi giao thức, mã và chế độ chạy y hệt (đổi bất kỳ thứ gì -> thư mục mới)
    sig = hashlib.sha256()
    for f in [BENCH / 'GIAO_THUC.md', HERE / 'benchmark_v4.py', HERE / 'benchmark_prep.py',
              HERE / 'benchmark_v3_reference.py']:
        sig.update(f.read_bytes())
    sig.update(str(args.smoke).encode())
    ckpt = None
    if args.checkpoint_dir is not None:
        ckpt = args.checkpoint_dir / f'_diem_dung_{sig.hexdigest()[:12]}'
        ckpt.mkdir(parents=True, exist_ok=True)
    info['run_signature'] = sig.hexdigest()
    log('Giao thức SHA-256', protocol_sha[:16], '| train', info['n_train'], '| điểm dừng', ckpt.name if ckpt else 'không')
    result = {'info': info}
    for task in ['binary', 'multi']:
        X_t, y_t = data[task]
        outer = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=OUTER_SEED).split(X_t, y_t))
        if args.smoke:
            outer = outer[:2]
        fams = families(task, smoke=args.smoke)
        log(task, 'số cấu hình mỗi họ:', {f: n_configs(g) for f, (_, g) in fams.items()})
        rec = nested(task, X_t, y_t, outer, fams, ckpt=ckpt)
        summ, winner, rows = summarize(task, rec)
        rows.to_csv(out / f'nested_rows_{task}.csv', index=False)
        summ.to_csv(out / f'nested_summary_{task}.csv')
        log(task, 'ỨNG VIÊN THẮNG (nested):', winner)
        flat, best_params = flat_search(task, X_t, y_t, fams, out, n_repeats=1 if args.smoke else 5, ckpt=ckpt)
        flat.to_csv(out / f'flat_{task}.csv', index=False)
        # Thử nghiệm phụ: tỉ số De Ritis cho 3 họ đứng đầu (biến thể ngưỡng mặc định)
        base = summ[summ['kind'] == 'candidate']
        top = [c for c in base.index if TUNED not in c][:1 if args.smoke else 3]
        fams_r = {f: g for f, g in families(task, ratio=True, smoke=args.smoke).items() if f in top}
        rec_r = nested(task, X_t, y_t, outer, fams_r, references=False, tune=False, tag=" + De Ritis", ckpt=ckpt)
        ab = []
        p = PRIMARY[task][0]
        rows_r = pd.DataFrame(rec_r.rows)
        for f in top:
            a = rows.loc[rows.candidate == f].sort_values('fold')[p].to_numpy()
            b = rows_r.loc[rows_r.candidate == f + ' + De Ritis'].sort_values('fold')[p].to_numpy()
            t, pv = corrected_t(b, a)
            ab.append({'family': f, 'without_mean': a.mean(), 'with_ratio_mean': b.mean(), 'diff': b.mean() - a.mean(),
                       't': t, 'p': pv, 'folds_better': int((b > a).sum()), 'n_folds': len(a)})
        ab = pd.DataFrame(ab)
        ab.to_csv(out / f'ablation_deritis_{task}.csv', index=False)
        rows_r.to_csv(out / f'ablation_deritis_rows_{task}.csv', index=False)
        # Cấu hình cuối cho mô hình thắng (chưa đụng test)
        fam_w = winner.replace(TUNED, '')
        params = best_params[fam_w]
        final = clone(fams[fam_w][0]).set_params(**params)
        threshold = None
        if winner.endswith(TUNED):
            tuned = TunedThresholdClassifierCV(final, scoring=F2, cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
                                               n_jobs=-1).fit(X_t, y_t)
            threshold = float(tuned.best_threshold_)
        w = summ.loc[winner]
        ties = [c for c in summ.index if summ.loc[c, 'kind'] == 'candidate' and c != winner
                and summ.loc[c, 'p_vs_winner'] >= 0.05]
        result[task] = {
            'winner': winner, 'winner_family': fam_w, 'final_params': params, 'final_threshold': threshold,
            'nested_mean': w[f'{p}_mean'], 'nested_std': w[f'{p}_std'], 'nested_pooled': w[f'{p}_pooled'],
            'not_significantly_different_from_winner': ties,
            'v3_nested_mean': summ.loc['Quy trình v3 (bản chính hiện tại)', f'{p}_mean'],
            'v3_p_vs_winner': summ.loc['Quy trình v3 (bản chính hiện tại)', 'p_vs_winner'],
            'v4_procedure_nested_mean': summ.loc['Quy trình v4 (chọn họ trong inner CV)', f'{p}_mean'],
            'v4_family_choices': rows.loc[rows.candidate == 'Quy trình v4 (chọn họ trong inner CV)', 'chosen_family'].tolist(),
            'v3_family_choices': rows.loc[rows.candidate == 'Quy trình v3 (bản chính hiện tại)', 'chosen_family'].tolist(),
            'deritis_ablation': ab.to_dict('records')}
        save_json(out / 'ket_luan.json', result)
        log(task, 'XONG. Thắng:', winner, '| tham số:', params, '| ngưỡng:', threshold)
    result['info']['minutes'] = round((time.time() - t_start) / 60, 1)
    save_json(out / 'ket_luan.json', result)
    log('HOÀN TẤT sau', result['info']['minutes'], 'phút')


if __name__ == '__main__':
    main()
