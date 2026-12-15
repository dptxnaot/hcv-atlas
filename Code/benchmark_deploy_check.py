"""Đo nested CV của đúng pipeline sẽ triển khai cho bài nhị phân (chỉ dùng train, không nạp test).

Bản chuyển nguyên từ kiem_pipeline_trien_khai.py (3_Doi_chieu, 08/12); chỉ đổi đường dẫn.
v4 chọn SVM bằng nhãn của SVC gốc (dấu của decision_function). Bản triển khai bọc SVC trong
CalibratedClassifierCV(sigmoid, cv=5, ensemble=False) và lấy nhãn = xác suất hiệu chuẩn >= 0,5,
để nhãn luôn khớp xác suất hiển thị trên app. Script này:
  1. dựng lại đúng 10 fold ngoài của benchmark_v4.py (RepeatedStratifiedKFold 5x2, seed 20261208);
  2. ở mỗi fold lấy đúng tham số SVM mà vòng trong của v4 đã chọn (nested_rows_binary.csv);
  3. kiểm tra SVC gốc tái tạo đúng F2 đã lưu, rồi đo bản hiệu chuẩn trên cùng fold;
  4. so hai bản bằng t-test hiệu chỉnh Nadeau–Bengio.
Bổ sung (08/12, sau khi thấy ngưỡng 0,5 làm Recall giảm): đo thêm biến thể hiệu chuẩn + ngưỡng tối ưu F2
(TunedThresholdClassifierCV, CV 5 fold trong phần train của fold ngoài, seed 142+fold như v4). Luật ghi trước khi
chạy: trong hai biến thể có nhãn khớp xác suất (ngưỡng 0,5; ngưỡng F2), triển khai biến thể có F2 nested TB cao hơn.
Chạy sau benchmark_v4.py: python -X utf8 Code/benchmark_deploy_check.py
"""
from pathlib import Path
import json, sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent          # Code/
KT = HERE.parent
sys.path.insert(0, str(HERE))

from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, TunedThresholdClassifierCV
from sklearn.svm import SVC
from project_core import load_dataset
import benchmark_v4 as v4

raw, X, yb, ym = load_dataset(KT)
split = json.loads((KT / 'Results' / 'split_indices.json').read_text(encoding='utf-8'))
Xt = X.iloc[split['binary_train']].reset_index(drop=True)
yt = yb.iloc[split['binary_train']].reset_index(drop=True)
outer = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=v4.OUTER_SEED).split(Xt, yt))
OUT = v4.BENCH
rows = pd.read_csv(OUT / 'nested_rows_binary.csv')
svm = rows[rows.candidate == 'Support Vector Machine'].sort_values('fold')
assert len(svm) == 10

out = []
for fid, (tr, te) in enumerate(outer):
    r = svm[svm.fold == fid].iloc[0]
    params = json.loads(r['params'])
    base = v4.make_pipe(SVC(random_state=v4.SEED)).set_params(**params)
    Xtr, Xte, ytr, yte = Xt.iloc[tr], Xt.iloc[te], yt.iloc[tr], yt.iloc[te]
    raw_pred = base.fit(Xtr, ytr).predict(Xte)
    raw_m = v4.bin_metrics(yte, raw_pred)
    assert abs(raw_m['f2'] - r['f2']) < 1e-12, (fid, raw_m['f2'], r['f2'])   # tái tạo đúng v4
    params_svc = {k.replace('clf__', 'clf__estimator__') if k.startswith('clf__') else k: v for k, v in params.items()}
    cal = v4.make_pipe(CalibratedClassifierCV(SVC(random_state=v4.SEED), method='sigmoid', cv=5, ensemble=False))
    cal.set_params(**params_svc).fit(Xtr, ytr)
    proba = cal.predict_proba(Xte)[:, 1]
    pred = cal.predict(Xte)
    assert (pred == (proba >= 0.5).astype(int)).all()               # nhãn luôn khớp xác suất
    m = v4.bin_metrics(yte, pred, proba, proba)
    tuned = TunedThresholdClassifierCV(v4.make_pipe(CalibratedClassifierCV(SVC(random_state=v4.SEED), method='sigmoid', cv=5,
                                       ensemble=False)).set_params(**params_svc), scoring=v4.F2, n_jobs=-1,
                                       cv=StratifiedKFold(5, shuffle=True, random_state=v4.SEED + 100 + fid)).fit(Xtr, ytr)
    tp_ = tuned.predict(Xte)
    tproba = tuned.estimator_.predict_proba(Xte)[:, 1]
    assert (tp_ == (tproba >= tuned.best_threshold_).astype(int)).all()   # nhãn = xác suất >= ngưỡng
    mt = v4.bin_metrics(yte, tp_, tproba, tproba)
    out.append({'fold': fid, 'params': json.dumps(params, ensure_ascii=False),
                'raw_f2': raw_m['f2'], 'raw_recall': raw_m['recall'], 'raw_precision': raw_m['precision'],
                'cal_f2': m['f2'], 'cal_recall': m['recall'], 'cal_precision': m['precision'],
                'cal_specificity': m['specificity'], 'cal_brier': m['brier'], 'cal_roc_auc': m['roc_auc'],
                'cal_tp': m['tp'], 'cal_fn': m['fn'], 'cal_fp': m['fp'], 'cal_tn': m['tn'],
                'labels_changed': int((pred != raw_pred).sum()),
                'thr': float(tuned.best_threshold_), 'thr_f2': mt['f2'], 'thr_recall': mt['recall'],
                'thr_precision': mt['precision'], 'thr_specificity': mt['specificity'],
                'thr_tp': mt['tp'], 'thr_fn': mt['fn'], 'thr_fp': mt['fp'], 'thr_tn': mt['tn']})
df = pd.DataFrame(out)
t, p = v4.corrected_t(df.cal_f2, df.raw_f2)
summary = {'raw_f2_mean': df.raw_f2.mean(), 'raw_f2_std': df.raw_f2.std(),
           'cal_f2_mean': df.cal_f2.mean(), 'cal_f2_std': df.cal_f2.std(),
           'cal_recall_mean': df.cal_recall.mean(), 'cal_precision_mean': df.cal_precision.mean(),
           'cal_specificity_mean': df.cal_specificity.mean(), 'cal_brier_mean': df.cal_brier.mean(),
           'cal_roc_auc_mean': df.cal_roc_auc.mean(), 'labels_changed_total': int(df.labels_changed.sum()),
           'n_outer_rows_total': int(sum(len(te) for _, te in outer)), 't_cal_vs_raw': t, 'p_cal_vs_raw': p,
           'folds_cal_better': int((df.cal_f2 > df.raw_f2).sum()), 'folds_cal_worse': int((df.cal_f2 < df.raw_f2).sum()),
           'thr_f2_mean': df.thr_f2.mean(), 'thr_f2_std': df.thr_f2.std(), 'thr_recall_mean': df.thr_recall.mean(),
           'thr_precision_mean': df.thr_precision.mean(), 'thr_specificity_mean': df.thr_specificity.mean(),
           'thr_threshold_median': df.thr.median(), 'thr_threshold_min': df.thr.min(), 'thr_threshold_max': df.thr.max(),
           't_thr_vs_raw': v4.corrected_t(df.thr_f2, df.raw_f2)[0], 'p_thr_vs_raw': v4.corrected_t(df.thr_f2, df.raw_f2)[1],
           't_thr_vs_cal': v4.corrected_t(df.thr_f2, df.cal_f2)[0], 'p_thr_vs_cal': v4.corrected_t(df.thr_f2, df.cal_f2)[1]}
df.to_csv(OUT / 'kiem_pipeline_trien_khai_binary.csv', index=False)
v4.save_json(OUT / 'kiem_pipeline_trien_khai_binary.json', summary)
print(df[['fold', 'raw_f2', 'cal_f2', 'thr', 'thr_f2', 'thr_recall', 'thr_precision', 'labels_changed']].round(4).to_string(index=False))
print(json.dumps(v4.clean(summary), ensure_ascii=False, indent=1))
