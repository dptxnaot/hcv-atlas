"""DA06 - So sánh mô hình cơ sở (baseline, tham số mặc định) với mô hình đã tinh chỉnh, chỉ trên tập TRAIN.

Baseline của mỗi họ = đúng pipeline của Code/benchmark_v4.py nhưng KHÔNG chạy lưới tham số:
điền trung vị + StandardScaler (cây và tổ hợp cây chỉ điền trung vị), không xử lý mất cân bằng,
siêu tham số mặc định của scikit-learn, ngưỡng mặc định. Các thiết lập cố định của benchmark
(số cây, max_iter, random_state, thành phần Soft Voting) giữ nguyên để chênh lệch chỉ do bước tinh chỉnh.

Baseline được fit và chấm trên ĐÚNG 10 phần ngoài của nested CV (5 phần x 2 lần lặp, seed 20261208),
nên mỗi họ có một cặp điểm (mặc định, tinh chỉnh) trên từng phần và so được bằng t-test ghép cặp
có hiệu chỉnh Nadeau-Bengio. Điểm "tinh chỉnh" đọc từ Results/benchmark_v4/nested_rows_*.csv.
Không nạp tập kiểm tra.

Chạy (khoảng 1 phút):
    python -X utf8 Code/baseline_comparison.py                    # ghi Results/baseline_comparison.{csv,json}
    python -X utf8 Code/baseline_comparison.py --output-dir <dir> # ghi ra thư mục khác để đối chiếu
"""
from pathlib import Path
import argparse, hashlib, json, sys, time
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
KT = HERE.parent
sys.path.insert(0, str(HERE))

from sklearn.base import clone
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.dummy import DummyClassifier
import benchmark_v4 as bm
from project_core import load_dataset

METRICS = {'binary': ['f2', 'recall', 'precision', 'specificity'],
           'multi': ['macro_f1', 'balanced_accuracy'] + ['recall_' + s for s in bm.SHORT5]}
DEPLOYED = 'SVM triển khai (hiệu chuẩn + ngưỡng F2)'


def outer_folds(X, y):
    return list(RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=bm.OUTER_SEED).split(X, y))


def check_alignment(task, X, y, outer, tuned_rows):
    """Bảo đảm các phần chia ở đây trùng với phần chia của nested CV đã lưu."""
    name = 'Dummy: luôn đoán có bệnh' if task == 'binary' else 'Dummy: đoán lớp đông nhất'
    saved = tuned_rows[tuned_rows.candidate == name].sort_values('fold')
    p = bm.PRIMARY[task][0]
    for fid, (tr, te) in enumerate(outer):
        d = DummyClassifier(strategy='constant', constant=1) if task == 'binary' else DummyClassifier(strategy='most_frequent')
        m, _ = bm.evaluate(task, bm.make_pipe(d, 'none').fit(X.iloc[tr], y.iloc[tr]), X.iloc[tr], y.iloc[tr],
                           X.iloc[te], y.iloc[te])
        row = saved.iloc[fid]
        assert int(row['n_test']) == len(te), (task, fid, 'n_test')
        assert abs(row[p] - m[p]) < 1e-12, (task, fid, row[p], m[p])
        if task == 'binary':
            assert int(row['tp']) + int(row['fn']) == int(y.iloc[te].sum()), (task, fid, 'positives')


def run_task(task, X, y):
    tuned_rows = pd.read_csv(KT / 'Results' / 'benchmark_v4' / f'nested_rows_{task}.csv')
    outer = outer_folds(X, y)
    check_alignment(task, X, y, outer, tuned_rows)
    p = bm.PRIMARY[task][0]
    rows, per_fold = [], {}
    for fam, (pipe, _grid) in bm.families(task).items():
        t0 = time.time()
        base_scores = {k: [] for k in METRICS[task]}
        for fid, (tr, te) in enumerate(outer):
            est = clone(pipe).fit(X.iloc[tr], y.iloc[tr])
            m, _ = bm.evaluate(task, est, X.iloc[tr], y.iloc[tr], X.iloc[te], y.iloc[te], calibrate_if_no_proba=False)
            for k in METRICS[task]:
                base_scores[k].append(m[k])
        tuned = tuned_rows[tuned_rows.candidate == fam].sort_values('fold')
        assert len(tuned) == len(outer), (task, fam)
        a, b = np.array(base_scores[p]), tuned[p].to_numpy()
        t, pv = bm.corrected_t(b, a)
        row = {'task': task, 'family': fam, 'n_folds': len(outer),
               'baseline_params': json.dumps(bm.clean({k: v for k, v in pipe.get_params().items()
                                                        if k in ('prep__kind', 'ros')}), ensure_ascii=False)}
        for k in METRICS[task]:
            row[f'baseline_{k}_mean'] = float(np.mean(base_scores[k]))
            row[f'baseline_{k}_std'] = float(np.std(base_scores[k], ddof=1))
            row[f'tuned_{k}_mean'] = float(tuned[k].mean())
        row.update({f'tuned_{p}_std': float(tuned[p].std(ddof=1)), 'gain': float(b.mean() - a.mean()),
                    'folds_improved': int((b > a + 1e-12).sum()), 'folds_worse': int((b < a - 1e-12).sum()),
                    't': t, 'p': pv, 'seconds': round(time.time() - t0, 1)})
        rows.append(row)
        per_fold[fam] = {'baseline': a.tolist(), 'tuned': b.tolist()}
        bm.log(task, fam, p, 'mặc định', round(a.mean(), 4), '-> tinh chỉnh', round(b.mean(), 4), '| p', round(pv, 3))
    if task == 'binary':
        # Pipeline triển khai (mục 5.4): SVM đã tinh chỉnh + hiệu chuẩn sigmoid + ngưỡng F2, cùng 10 phần ngoài
        dep = pd.read_csv(KT / 'Results' / 'benchmark_v4' / 'kiem_pipeline_trien_khai_binary.csv').sort_values('fold')
        base = np.array(per_fold['Support Vector Machine']['baseline'])
        b = dep['thr_f2'].to_numpy()
        t, pv = bm.corrected_t(b, base)
        svm = next(r for r in rows if r['family'] == 'Support Vector Machine')
        rows.append({'task': task, 'family': DEPLOYED, 'n_folds': len(b),
                     'baseline_f2_mean': svm['baseline_f2_mean'], 'baseline_f2_std': svm['baseline_f2_std'],
                     'baseline_recall_mean': svm['baseline_recall_mean'],
                     'baseline_precision_mean': svm['baseline_precision_mean'],
                     'baseline_specificity_mean': svm['baseline_specificity_mean'],
                     'tuned_f2_mean': float(b.mean()), 'tuned_f2_std': float(b.std(ddof=1)),
                     'tuned_recall_mean': float(dep['thr_recall'].mean()),
                     'tuned_precision_mean': float(dep['thr_precision'].mean()),
                     'tuned_specificity_mean': float(dep['thr_specificity'].mean()),
                     'gain': float(b.mean() - base.mean()), 'folds_improved': int((b > base + 1e-12).sum()),
                     'folds_worse': int((b < base - 1e-12).sum()), 't': t, 'p': pv})
        per_fold[DEPLOYED] = {'baseline': base.tolist(), 'tuned': b.tolist()}
    dummy = tuned_rows[tuned_rows.candidate == 'Dummy: đoán lớp đông nhất'][p]
    return rows, per_fold, {'dummy_most_frequent_mean': float(dummy.mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output-dir', type=Path, default=KT / 'Results')
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    _, X, yb, ym = load_dataset(KT)
    split = json.loads((KT / 'Results' / 'split_indices.json').read_text(encoding='utf-8'))
    data = {'binary': (X.iloc[split['binary_train']].reset_index(drop=True), yb.iloc[split['binary_train']].reset_index(drop=True)),
            'multi': (X.iloc[split['multiclass_train']].reset_index(drop=True), ym.iloc[split['multiclass_train']].reset_index(drop=True))}
    result = {'info': {'test_rows_used': 0, 'outer': '5-fold x 2 repeats, seed 20261208 (same folds as nested CV)',
                       'baseline': 'benchmark_v4 pipeline without grid search: default hyperparameters, StandardScaler '
                                   '(trees: median imputation only), no imbalance handling, default threshold',
                       'tuned_source': 'Results/benchmark_v4/nested_rows_{binary,multi}.csv',
                       'test': 'Nadeau-Bengio corrected paired t-test over the 10 outer folds',
                       'data_sha256': hashlib.sha256((KT / 'Data' / 'HepatitisCdata.csv').read_bytes()).hexdigest(),
                       'n_train': {t: int(len(v[1])) for t, v in data.items()}}}
    all_rows = []
    for task in ['binary', 'multi']:
        rows, folds, extra = run_task(task, *data[task])
        all_rows += rows
        result[task] = {'rows': rows, 'per_fold': folds, **extra}
    result['info']['seconds'] = round(time.time() - t0, 1)
    pd.DataFrame(all_rows).to_csv(args.output_dir / 'baseline_comparison.csv', index=False)
    bm.save_json(args.output_dir / 'baseline_comparison.json', result)
    bm.log('XONG', args.output_dir / 'baseline_comparison.csv', f'({result["info"]["seconds"]} s)')


if __name__ == '__main__':
    main()
