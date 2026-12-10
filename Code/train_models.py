"""DA06 v4 - Bước 2/2: dựng, huấn luyện và lưu hai mô hình triển khai; đánh giá tập test đúng một lần.

Bước 1 (chạy trước, khoảng 1,5 giờ): Code/benchmark_v4.py so sánh 10 họ thuật toán bằng nested CV
(5 fold x 2 lần lặp ngoài, 5 fold trong) CHỈ trên tập train, theo giao thức chốt trước
Results/benchmark_v4/GIAO_THUC.md; Code/benchmark_deploy_check.py đo nested CV của đúng pipeline nhị phân
sẽ triển khai. Script này đọc các quyết định đã lưu đó, KHÔNG chọn lại mô hình:
  1. kiểm tra giao thức, dữ liệu và phép chia khớp với lần benchmark;
  2. dựng hai pipeline theo cấu trúc imputer -> scaler -> clf mà ứng dụng dùng, kiểm tra cho cùng kết quả với
     pipeline của benchmark trên tập train;
  3. nhị phân: SVM được hiệu chuẩn sigmoid (Platt, CV 5 fold) và ngưỡng xác suất tối ưu F2 tìm bằng CV 5 fold
     trên train; nhãn = 1 khi xác suất hiệu chuẩn >= ngưỡng, nên nhãn luôn khớp xác suất hiển thị;
  4. chỉ sau đó mới dự đoán tập test, ghi kết quả, hình và metadata (ghi nháp rồi mới công bố).
Tập test cố định đã được xem ở các phiên bản trước; kết quả test chỉ mang tính mô tả.
"""
from pathlib import Path
import argparse, hashlib, json, platform, sys, warnings, os, shutil, tempfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import joblib, sklearn, scipy, imblearn
from scipy.stats import beta
from threadpoolctl import threadpool_limits
from joblib import parallel_backend
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import (train_test_split, StratifiedKFold, cross_validate,
                                     TunedThresholdClassifierCV, FixedThresholdClassifier)
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import StandardScaler, RobustScaler, PowerTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, fbeta_score,
    make_scorer, roc_auc_score, average_precision_score, confusion_matrix, classification_report,
    balanced_accuracy_score, brier_score_loss, roc_curve, precision_recall_curve)
from sklearn.dummy import DummyClassifier
from sklearn.svm import SVC
from sklearn.tree import plot_tree
from sklearn.ensemble import RandomForestClassifier
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import RandomOverSampler, SMOTE
from project_core import RUNTIME, FEATURES, CLASS_NAMES, DISPLAY_NAMES, CATEGORY_MAP, load_dataset
import benchmark_v4 as bench

SEED = 42
BENCH = RUNTIME / 'Results' / 'benchmark_v4'
F2 = make_scorer(fbeta_score, beta=2, zero_division=0)
BINARY_SCORING = {'f2': F2, 'recall': 'recall', 'precision': make_scorer(precision_score, zero_division=0), 'f1': 'f1',
                  'accuracy': 'accuracy', 'average_precision': 'average_precision'}
CALIBRATION = {'method': 'sigmoid', 'cv': 5, 'ensemble': False}
# Tệp của quy trình v3 không còn được tạo; xóa khi công bố để không ai đọc nhầm số cũ.
OBSOLETE_RESULTS = ['nested_binary_predictions.csv', 'nested_multiclass_predictions.csv'] + [
    f'{task}_{family.replace(" ", "_")}_grid.csv' for task in ['binary', 'multi'] for family in
    ['Logistic Regression', 'Decision Tree', 'Gaussian Naive Bayes', 'K-Nearest Neighbors', 'Support Vector Machine',
     'Random Forest']]
BENCH_FILES = ['GIAO_THUC.md', 'ket_luan.json', 'nested_rows_binary.csv', 'nested_rows_multi.csv',
               'nested_summary_binary.csv', 'nested_summary_multi.csv', 'flat_binary.csv', 'flat_multi.csv',
               'ablation_deritis_binary.csv', 'ablation_deritis_multi.csv',
               'kiem_pipeline_trien_khai_binary.csv', 'kiem_pipeline_trien_khai_binary.json']


def clean(obj):
    if isinstance(obj, dict): return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)): return [clean(v) for v in obj]
    if isinstance(obj, np.ndarray): return obj.tolist()
    if isinstance(obj, (np.integer, np.floating)): return obj.item()
    if obj is None or isinstance(obj, (str, int, float, bool)): return obj
    return str(obj)


def save_json(path, data):
    Path(path).write_text(json.dumps(clean(data), ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ----------------------------------------------------------------------------- quyết định đã lưu của benchmark
def load_benchmark(data_hash):
    """Đọc và kiểm tra kết quả benchmark; dừng nếu thiếu tệp hoặc không khớp dữ liệu/giao thức."""
    missing = [name for name in BENCH_FILES if not (BENCH / name).is_file()]
    if missing:
        raise FileNotFoundError('Thiếu kết quả benchmark: ' + ', '.join(missing) +
                                '. Chạy Code/benchmark_v4.py rồi Code/benchmark_deploy_check.py trước.')
    decision = json.loads((BENCH / 'ket_luan.json').read_text(encoding='utf-8'))
    info = decision['info']
    if info['protocol_sha256'] != sha256(BENCH / 'GIAO_THUC.md'):
        raise ValueError('GIAO_THUC.md khác với giao thức đã dùng khi chạy benchmark')
    if info['data_sha256'] != data_hash or info['smoke'] or info['test_rows_used_in_experiment'] != 0:
        raise ValueError('Kết quả benchmark không thuộc dữ liệu này, là bản chạy thử, hoặc đã dùng dòng test')
    deploy = json.loads((BENCH / 'kiem_pipeline_trien_khai_binary.json').read_text(encoding='utf-8'))
    # Luật ghi trước khi đo (benchmark_deploy_check.py): trong hai biến thể có nhãn khớp xác suất,
    # triển khai biến thể có F2 nested trung bình cao hơn.
    variant = 'threshold' if deploy['thr_f2_mean'] > deploy['cal_f2_mean'] else 'half'
    return decision, deploy, variant


def scaler_for(kind):
    """Cùng phép biến đổi với benchmark_prep.Prep sau bước điền trung vị (Sex không có ô trống).

    Prep('std'/'yj') xuất các cột liên tục trước rồi Sex; ColumnTransformer dưới đây giữ đúng thứ tự đó.
    """
    if kind == 'none':
        return 'passthrough'
    continuous = [i for i, f in enumerate(FEATURES) if f != 'Sex']
    transform = StandardScaler() if kind == 'std' else PowerTransformer(method='yeo-johnson', standardize=True)
    return ColumnTransformer([('cont', transform, continuous), ('sex', StandardScaler(), [FEATURES.index('Sex')])])


def benchmark_parts(task, family, params):
    """Bộ phân loại (chưa fit) và kiểu tiền xử lý của cấu hình benchmark đã chọn."""
    pipe = clone(bench.families(task)[family][0]).set_params(**params)
    prep = pipe.named_steps['prep']
    if prep.ratio or pipe.named_steps['ros'] != 'passthrough':
        raise NotImplementedError('Cấu trúc imputer -> scaler -> clf của ứng dụng chưa hỗ trợ tỉ số De Ritis hay '
                                  'nhân bản mẫu; cần bổ sung trước khi triển khai cấu hình này.')
    return prep.kind, clone(pipe.named_steps['clf']), pipe


def deployed_pipeline(kind, classifier):
    return Pipeline([('imputer', SimpleImputer(strategy='median')), ('scaler', scaler_for(kind)), ('clf', classifier)])


def build_binary(decision, variant, Xtr, ytr):
    """SVM đã chọn + hiệu chuẩn sigmoid + ngưỡng F2 (tìm trên train), cấu trúc imputer -> scaler -> clf."""
    family, params = decision['binary']['winner_family'], decision['binary']['final_params']
    if decision['binary']['final_threshold'] is not None:
        raise NotImplementedError('Ứng viên thắng đã có ngưỡng riêng; quy trình hiệu chuẩn dưới đây giả định ngưỡng mặc định.')
    kind, svc, bench_pipe = benchmark_parts('binary', family, params)
    calibrated = CalibratedClassifierCV(svc, **CALIBRATION)
    threshold_cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    if variant == 'threshold':
        tuned = TunedThresholdClassifierCV(deployed_pipeline(kind, clone(calibrated)), scoring=F2, cv=threshold_cv).fit(Xtr, ytr)
        threshold = float(tuned.best_threshold_)
        reference = tuned.estimator_
        # Cùng thao tác trong cấu trúc của benchmark (Prep + CalibratedClassifierCV) phải cho cùng ngưỡng.
        bench_cal = clone(bench_pipe).set_params(clf=CalibratedClassifierCV(clone(svc), **CALIBRATION))
        bench_tuned = TunedThresholdClassifierCV(bench_cal, scoring=F2, cv=threshold_cv).fit(Xtr, ytr)
        np.testing.assert_allclose(bench_tuned.best_threshold_, threshold, rtol=0, atol=1e-12)
        np.testing.assert_allclose(bench_tuned.estimator_.predict_proba(Xtr), reference.predict_proba(Xtr), rtol=0, atol=1e-10)
    else:
        threshold, tuned = 0.5, None
        reference = deployed_pipeline(kind, clone(calibrated)).fit(Xtr, ytr)
    final = deployed_pipeline(kind, FixedThresholdClassifier(calibrated, threshold=threshold,
                                                             response_method='predict_proba')).fit(Xtr, ytr)
    probability = final.predict_proba(Xtr)
    np.testing.assert_allclose(probability, reference.predict_proba(Xtr), rtol=0, atol=1e-12)
    np.testing.assert_array_equal(final.predict(Xtr), (probability[:, 1] >= threshold).astype(int))
    if tuned is not None:
        np.testing.assert_array_equal(final.predict(Xtr), tuned.predict(Xtr))
    svc_params = svc.get_params()
    hyper = {'family': family, 'benchmark_parameters': params, 'preprocessing': kind,
             'svc': {k: svc_params[k] for k in ['kernel', 'C', 'gamma', 'class_weight', 'random_state']},
             'calibration': CALIBRATION, 'decision_threshold': threshold,
             'threshold_search': ('TunedThresholdClassifierCV, F2, StratifiedKFold(5, shuffle=True, random_state=42) '
                                  'trên toàn tập train' if variant == 'threshold' else 'ngưỡng 0,5')}
    return final, threshold, hyper, svc


def build_multiclass(decision, Xm, ym):
    family, params = decision['multi']['winner_family'], decision['multi']['final_params']
    kind, classifier, bench_pipe = benchmark_parts('multi', family, params)
    final = deployed_pipeline(kind, classifier).fit(Xm, ym)
    np.testing.assert_allclose(final.predict_proba(Xm), clone(bench_pipe).fit(Xm, ym).predict_proba(Xm), rtol=0, atol=1e-12)
    return final, {'family': family, 'benchmark_parameters': params, 'preprocessing': kind,
                   'classifier': {k: v for k, v in classifier.get_params().items() if not k.startswith('estimator')}}


def comparison_rows(task, decision):
    """Bảng 10 họ: điểm nested (ước lượng chính) và điểm 5x5 phẳng của cấu hình cuối mỗi họ."""
    p = 'f2' if task == 'binary' else 'macro_f1'
    summary = pd.read_csv(BENCH / f'nested_summary_{task}.csv', index_col=0)
    flat = pd.read_csv(BENCH / f'flat_{task}.csv').set_index('family')
    extra = (['recall', 'precision', 'f1', 'specificity', 'roc_auc'] if task == 'binary'
             else ['balanced_accuracy', 'accuracy', 'weighted_f1'])
    if 'n_fit_failed' not in flat:
        flat['n_fit_failed'] = np.nan
    rows = []
    for family in bench.ORDER:
        s = summary.loc[family]
        failed = flat.loc[family, 'n_fit_failed']
        if pd.isna(failed):
            # Lưới nhị phân chạy với error_score='raise' trước khi có cột này: không có fit lỗi nào.
            if task != 'binary':
                raise ValueError(f'Thiếu số lần fit lỗi của {family}')
            failed = 0
        row = {'model': family, f'nested_{p}': s[f'{p}_mean'], f'nested_{p}_std': s[f'{p}_std'],
               **{f'nested_{m}': s[f'{m}_mean'] for m in extra},
               'p_vs_nested_winner': None if family == decision[task]['winner'] else s['p_vs_winner'],
               'folds_beating_winner': int(s['folds_won_vs_winner']),
               f'flat_{p}': flat.loc[family, 'flat_mean'], f'flat_{p}_std': flat.loc[family, 'flat_std'],
               'n_configs': int(flat.loc[family, 'n_configs']), 'n_fit_failed_flat': int(failed),
               'parameters': json.loads(flat.loc[family, 'params'])}
        if task == 'binary':
            t = summary.loc[family + bench.TUNED]
            row.update({'nested_f2_threshold_tuned': t['f2_mean'], 'nested_f2_threshold_tuned_std': t['f2_std']})
        rows.append(clean(row))
    return rows


def nested_summaries(decision, deploy):
    """Nested CV của đúng hai pipeline triển khai (sai số chuẩn: SD mẫu, ddof=1, trên 10 fold ngoài)."""
    d = pd.read_csv(BENCH / 'kiem_pipeline_trien_khai_binary.csv').sort_values('fold')
    n = d[['thr_tp', 'thr_fn', 'thr_fp', 'thr_tn']].sum(axis=1)
    folds = pd.DataFrame({'fold': d.fold + 1, 'threshold': d.thr, 'f2': d.thr_f2, 'recall': d.thr_recall,
                          'precision': d.thr_precision, 'specificity': d.thr_specificity,
                          'f1': 2 * d.thr_tp / (2 * d.thr_tp + d.thr_fp + d.thr_fn),
                          'accuracy': (d.thr_tp + d.thr_tn) / n, 'roc_auc': d.cal_roc_auc, 'brier': d.cal_brier,
                          'tp': d.thr_tp, 'fn': d.thr_fn, 'fp': d.thr_fp, 'tn': d.thr_tn, 'n_validation': n,
                          'svm_parameters': d.params})
    np.testing.assert_allclose(folds.f2.mean(), deploy['thr_f2_mean'], rtol=0, atol=1e-12)
    metrics = ['f2', 'recall', 'precision', 'f1', 'specificity', 'accuracy', 'roc_auc', 'brier', 'threshold']
    design = {'outer_folds': 10, 'outer_design': 'RepeatedStratifiedKFold 5 fold x 2 lần lặp, seed 20261208',
              'inner_folds': 5, 'std_ddof': 1}
    binary = {**design, 'pipeline': 'Chọn tham số SVM trong 5 fold trong -> hiệu chuẩn sigmoid (CV 5) -> ngưỡng F2 (CV 5)',
              'rows': folds.to_dict('records'),
              'summary': {m: {'mean': float(folds[m].mean()), 'std': float(folds[m].std(ddof=1))} for m in metrics},
              'source': 'Results/benchmark_v4/kiem_pipeline_trien_khai_binary.csv',
              'interpretation': 'Ước lượng trên train của cả quy trình triển khai; dữ liệu đã được khám phá trước, '
                                'không phải kiểm định bên ngoài.'}
    rows = pd.read_csv(BENCH / 'nested_rows_multi.csv')
    family = decision['multi']['winner']
    r = rows[rows.candidate == family].sort_values('fold')
    cols = ['macro_f1', 'balanced_accuracy', 'accuracy', 'weighted_f1'] + [c for c in r.columns if c.startswith('recall_')]
    multi = {**design, 'pipeline': f'{family}: chọn tham số trong 5 fold trong, nhãn = argmax xác suất',
             'rows': r.assign(fold=r.fold + 1)[['fold', 'n_test', 'params'] + cols].to_dict('records'),
             'summary': {m: {'mean': float(r[m].mean()), 'std': float(r[m].std(ddof=1))} for m in cols},
             'source': 'Results/benchmark_v4/nested_rows_multi.csv', 'interpretation': binary['interpretation']}
    return clean(binary), clean(multi)


# ----------------------------------------------------------------------------- đánh giá và hình
def binary_metrics(y, pred, prob):
    cm = confusion_matrix(y, pred, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]
    n = tp + fn
    low = 0.0 if tp == 0 else float(beta.ppf(.025, tp, n - tp + 1))
    high = 1.0 if tp == n else float(beta.ppf(.975, tp + 1, n - tp))
    return {'accuracy': accuracy_score(y, pred), 'precision': precision_score(y, pred, zero_division=0),
        'recall': recall_score(y, pred, zero_division=0), 'specificity': tn/(tn+fp),
        'f1': f1_score(y, pred, zero_division=0), 'f2': fbeta_score(y, pred, beta=2, zero_division=0),
        'roc_auc': roc_auc_score(y, prob), 'average_precision': average_precision_score(y, prob),
        'brier': brier_score_loss(y, prob),
        'recall_95ci_clopper_pearson': [low, high], 'confusion_matrix': cm.tolist(),
        'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp, 'n_test': len(y), 'n_positive': n}


def cv_stats(scores):
    return {k.removeprefix('test_'): {'mean': float(v.mean()), 'std': float(v.std()), 'folds': v.tolist()}
            for k, v in scores.items() if k.startswith('test_')}


def ablations(X, y, svc):
    """So sánh chẩn đoán cách tiền xử lý với SVC đã chọn, tắt class_weight; không đổi mô hình triển khai."""
    clf = clone(svc).set_params(class_weight=None)
    imputer = lambda: SimpleImputer(strategy='median')
    variants = {
        'median_standard_no_resampling': Pipeline([('imputer', imputer()), ('scaler', StandardScaler()), ('clf', clone(clf))]),
        'median_yeojohnson_no_resampling': Pipeline([('imputer', imputer()), ('scaler', scaler_for('yj')), ('clf', clone(clf))]),
        'median_robust_no_resampling': Pipeline([('imputer', imputer()), ('scaler', RobustScaler()), ('clf', clone(clf))]),
        'scaled_KNN_imputation': Pipeline([('scaler', StandardScaler()), ('imputer', KNNImputer(n_neighbors=5)), ('clf', clone(clf))]),
        'median_yeojohnson_random_oversampling': ImbPipeline([('imputer', imputer()), ('scaler', scaler_for('yj')), ('resample', RandomOverSampler(random_state=SEED)), ('clf', clone(clf))]),
        'legacy_raw_KNN_robust_SMOTE': ImbPipeline([('imputer', KNNImputer(n_neighbors=5)), ('scaler', RobustScaler()), ('resample', SMOTE(random_state=SEED)), ('clf', clone(clf))])}
    rows = []
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for name, pipe in variants.items():
        score = cross_validate(pipe, X, y, cv=cv, scoring=BINARY_SCORING, n_jobs=2, error_score='raise')
        row = {'variant': name, 'classifier': clf.__class__.__name__}
        for k, v in score.items():
            if k.startswith('test_'): row[k[5:]+'_mean'] = float(v.mean()); row[k[5:]+'_std'] = float(v.std())
        rows.append(row)
    legacy = variants['legacy_raw_KNN_robust_SMOTE']
    scaled = legacy.named_steps['scaler'].fit_transform(legacy.named_steps['imputer'].fit_transform(X))
    resampled, _ = legacy.named_steps['resample'].fit_resample(scaled, y)
    original_sex = legacy.named_steps['scaler'].inverse_transform(resampled)[:, FEATURES.index('Sex')]
    fractional = int((~(np.isclose(original_sex,0) | np.isclose(original_sex,1))).sum())
    return {'rows': rows, 'legacy_fractional_sex_count_on_train': fractional,
            'note': 'Diagnostic 5-fold CV contrasts with the selected SVC fixed, class_weight disabled, default margin '
                    'threshold and no calibration. Not a joint optimization; no test was used. The benchmark searched '
                    'StandardScaler vs Yeo-Johnson and class_weight/oversampling inside its grids.'}


def plot_results(raw, X, y, test_binary, test_multi, y_test, probabilities, importances, out):
    sns.set_theme(style='whitegrid', font='DejaVu Sans')
    def save(name): plt.tight_layout(); plt.savefig(out/name, dpi=180, bbox_inches='tight'); plt.close()
    fig, ax = plt.subplots(figsize=(7,4)); counts=raw.Category.value_counts().reindex(['0=Blood Donor','0s=suspect Blood Donor','1=Hepatitis','2=Fibrosis','3=Cirrhosis']);ax.bar(CLASS_NAMES,counts,color='#21618c');ax.set_ylabel('Number of observations');ax.tick_params(axis='x',rotation=20);save('class_distribution.png')
    fig, ax=plt.subplots(figsize=(11,8));corr=X.assign(Category_Binary=y).corr();sns.heatmap(corr,annot=True,fmt='.2f',cmap='coolwarm',center=0,ax=ax);save('correlation_heatmap.png')
    fig, axes=plt.subplots(2,3,figsize=(12,7))
    for col, ax in zip(['AST','ALT','GGT','BIL','ALB','CHE'],axes.flat): sns.boxplot(x=y,y=X[col],ax=ax,color='#a9cce3');ax.set_xlabel('Binary dataset group');ax.set_title(col)
    save('eda_biomarkers_boxplot.png')
    for cm,name,labels in [(test_binary['confusion_matrix'],'confusion_matrix.png',['Blood Donor','Other categories']),
                            (test_multi['confusion_matrix'],'confusion_matrix_multiclass.png',CLASS_NAMES)]:
        fig,ax=plt.subplots(figsize=(8,6));sns.heatmap(cm,annot=True,fmt='d',cmap='Blues',xticklabels=labels,yticklabels=labels,ax=ax);ax.set_xlabel('Predicted');ax.set_ylabel('Actual');save(name)
    fig,ax=plt.subplots(figsize=(6,5));fpr,tpr,_=roc_curve(y_test,probabilities);ax.plot(fpr,tpr,label=f"AUC = {test_binary['roc_auc']:.4f}");ax.plot([0,1],[0,1],'--',color='gray');ax.set_xlabel('False positive rate');ax.set_ylabel('True positive rate');ax.legend();save('roc_curve.png')
    fig,ax=plt.subplots(figsize=(6,5));p,r,_=precision_recall_curve(y_test,probabilities);ax.plot(r,p,label=f"AP = {test_binary['average_precision']:.4f}");ax.axhline(float(y_test.mean()),linestyle='--',color='gray',label='Test prevalence');ax.set_xlabel('Recall');ax.set_ylabel('Precision');ax.legend();save('precision_recall_curve.png')
    fig,ax=plt.subplots(figsize=(8,5));ranked=sorted(importances,key=lambda a: a['importance']);ax.barh([r['feature'] for r in ranked],[r['importance'] for r in ranked]);ax.set_xlabel('Random Forest mean decrease in impurity (diagnostic comparator)');save('feature_importance.png')


def training_reference(results, old_path):
    """Preserve the original historical comparison through repeated training runs."""
    existing=json.loads(old_path.read_text(encoding='utf-8')) if old_path.exists() else {}
    reference_path=results/'previous_metadata_reference.json'
    if not reference_path.exists() and existing and existing.get('schema_version') != 2:
        save_json(reference_path,existing)
    return json.loads(reference_path.read_text(encoding='utf-8')) if reference_path.exists() else existing


def main_version_reference(results, old_path):
    """Giữ metadata của bản chính ngay trước v4 (lần đầu chạy v4) để so test cũ/mới trên cùng tập test."""
    reference_path=results/'pre_v4_metadata_reference.json'
    if not reference_path.exists() and old_path.exists():
        existing=json.loads(old_path.read_text(encoding='utf-8'))
        if not str(existing.get('run_id','')).startswith('DA06-v4'):
            save_json(reference_path,existing)
    return json.loads(reference_path.read_text(encoding='utf-8')) if reference_path.exists() else {}


def train_study(args, output_root, before, before_main):
    """Build a complete study in a staging directory before publishing any file."""
    results=output_root/'Results'; models=output_root/'Models'; figs=output_root/'Figures'
    for d in [results,models,figs]: d.mkdir(exist_ok=True)
    raw,X,y,ym=load_dataset()
    data_hash=sha256(RUNTIME/'Data/HepatitisCdata.csv')
    decision,deploy,variant=load_benchmark(data_hash)
    source_names=['train_models.py','project_core.py','study_validation.py','benchmark_v4.py','benchmark_prep.py',
                  'benchmark_v3_reference.py','benchmark_deploy_check.py']
    source_hashes={name:sha256(RUNTIME/'Code'/name) for name in source_names}
    bench_hashes={name:sha256(BENCH/name) for name in BENCH_FILES}
    signature={'data':data_hash,'seed':SEED,'test_size':.2,'sources':source_hashes,'benchmark':bench_hashes,
               'sklearn':sklearn.__version__,'calibration':CALIBRATION,'deploy_variant':variant}
    signature_hash=hashlib.sha256(json.dumps(signature,sort_keys=True).encode('utf-8')).hexdigest()
    run_id='DA06-v4-'+data_hash[:10]+'-'+signature_hash[:12]
    train_idx,test_idx=train_test_split(np.arange(len(X)),test_size=.2,stratify=y,random_state=SEED)
    mt,me=train_test_split(np.arange(len(X)),test_size=.2,stratify=ym,random_state=SEED)
    splits={'binary_train':train_idx,'binary_test':test_idx,'multiclass_train':mt,'multiclass_test':me}
    saved=json.loads((RUNTIME/'Results/split_indices.json').read_text(encoding='utf-8'))
    if any(saved[k]!=v.tolist() for k,v in splits.items()):
        raise ValueError('Phép chia train/test khác phép chia benchmark đã dùng')
    save_json(results/'split_indices.json',splits)
    Xtr,ytr=X.iloc[train_idx],y.iloc[train_idx]; Xm,ymtr=X.iloc[mt],ym.iloc[mt]
    with parallel_backend('threading'),threadpool_limits(limits=1):
        dummy=Pipeline([('imputer',SimpleImputer(strategy='median')),('clf',DummyClassifier(strategy='most_frequent'))])
        dummy_cv=cv_stats(cross_validate(dummy,Xtr,ytr,cv=StratifiedKFold(5,shuffle=True,random_state=SEED),scoring=BINARY_SCORING,error_score='raise'))
        binary,threshold,binary_hyper,svc=build_binary(decision,variant,Xtr,ytr)
        multi,multi_hyper=build_multiclass(decision,Xm,ymtr)
        ablation=ablations(Xtr,ytr,svc)
    rows=comparison_rows('binary',decision); multi_rows=comparison_rows('multi',decision)
    nested_bin,nested_multi=nested_summaries(decision,deploy)
    # TEST IS USED HERE ONLY AFTER THE MODELS ABOVE ARE FIXED AND FITTED.
    pred=binary.predict(X.iloc[test_idx]);prob=binary.predict_proba(X.iloc[test_idx])[:,1]
    np.testing.assert_array_equal(pred,(prob>=threshold).astype(int))
    metrics=binary_metrics(y.iloc[test_idx],pred,prob)
    m_pred=multi.predict(X.iloc[me]);m_prob=multi.predict_proba(X.iloc[me])
    report=classification_report(ym.iloc[me],m_pred,labels=list(range(5)),target_names=CLASS_NAMES,output_dict=True,zero_division=0)
    multi_metrics={'accuracy':accuracy_score(ym.iloc[me],m_pred),'macro_f1':report['macro avg']['f1-score'],
        'weighted_f1':report['weighted avg']['f1-score'],'balanced_accuracy':balanced_accuracy_score(ym.iloc[me],m_pred),
        'per_class':report,'confusion_matrix':confusion_matrix(ym.iloc[me],m_pred,labels=list(range(5))).tolist()}
    dummy.fit(Xtr,ytr);dummy_pred=dummy.predict(X.iloc[test_idx])
    pred_df=pd.DataFrame({'source_index':test_idx,'y_true':y.iloc[test_idx].to_numpy(),'y_pred':pred,'probability_class1':prob})
    pred_df.to_csv(results/'binary_test_predictions.csv',index=False)
    m_df=pd.DataFrame({'source_index':me,'y_true':ym.iloc[me].to_numpy(),'y_pred':m_pred})
    for i,name in enumerate(CLASS_NAMES): m_df['probability_'+name.replace(' ','_')]=m_prob[:,i]
    m_df.to_csv(results/'multiclass_test_predictions.csv',index=False)
    # RF importance on the binary task is a diagnostic comparator; the binary model is the SVM.
    rf=deployed_pipeline('none',RandomForestClassifier(n_estimators=100,max_depth=5,random_state=SEED)).fit(Xtr,ytr)
    importances=[{'feature':f,'importance':float(v)} for f,v in zip(FEATURES,rf.named_steps['clf'].feature_importances_)]
    importances.sort(key=lambda a:-a['importance'])
    numeric=X.describe().round(4); numeric.to_csv(results/'descriptive_statistics.csv')
    groupstats=X.assign(binary=y).groupby('binary').agg(['median',lambda a:a.quantile(.25),lambda a:a.quantile(.75)])
    groupstats.to_csv(results/'biomarkers_by_group.csv')
    input_ranges={f:{'min':float(X[f].min()),'max':float(X[f].max())} for f in FEATURES}
    conclusion={task:{k:v for k,v in decision[task].items() if k!='deritis_ablation'} for task in ['binary','multi']}
    metadata={'schema_version':3,'run_id':run_id,'dataset_source':'UCI HCV data DOI 10.24432/C5D612',
        'training_provenance':{'signature_sha256':signature_hash,'source_sha256':source_hashes,
            'benchmark_sha256':bench_hashes,'benchmark_run_signature':decision['info']['run_signature'],
            'split_sha256':sha256(results/'split_indices.json')},
        'dataset_sha256':data_hash,'raw_dataset_shape':list(raw.shape),'num_features':12,'features':FEATURES,
        'class_distribution':raw.Category.value_counts().to_dict(),'missing_values':raw.isna().sum().to_dict(),
        'duplicates_without_id':int(raw.drop(columns=['Unnamed: 0']).duplicated().sum()),
        'binary_mapping':'0=Blood Donor -> 0; all other categories, including suspect -> 1',
        'multiclass_mapping':CATEGORY_MAP,
        'binary_positive_count':int(y.sum()),'seed':SEED,'test_size':.2,
        'selection_rule':('Giao thức Results/benchmark_v4/GIAO_THUC.md, chốt trước khi chạy: 10 họ thuật toán, nested CV '
                          '(5 fold x 2 lần lặp ngoài, 5 fold trong) chỉ trên train; chọn ứng viên có F2 (nhị phân) hoặc '
                          'Macro-F1 (đa lớp) nested trung bình cao nhất, chênh < 0,001 coi là hòa -> SD nhỏ hơn -> họ '
                          'đơn giản hơn -> ngưỡng mặc định. Tham số cuối: điểm CV 5 fold x 5 lần lặp cao nhất trên toàn '
                          'train. Nhị phân triển khai thêm hiệu chuẩn sigmoid và ngưỡng F2 theo luật ghi trước khi đo '
                          '(benchmark_deploy_check.py).'),
        'decision_threshold':threshold,
        'decision_rule':(f'Nhị phân: nhãn 1 khi xác suất hiệu chuẩn P(nhóm khác) >= {threshold:.6f} '
                         '(ngưỡng tối ưu F2 tìm bằng CV trên train). Đa lớp: lớp có xác suất trung bình cao nhất.'),
        'test_was_previously_viewed':True,
        'best_binary_model':decision['binary']['winner_family'],'best_multiclass_model':decision['multi']['winner_family'],
        'best_hyperparameters':binary_hyper,'best_multiclass_hyperparameters':multi_hyper,
        'metrics_test':metrics,'multiclass_metrics':multi_metrics,
        'binary_cv_comparison':rows,'multiclass_cv_comparison':multi_rows,
        'comparison_scores':'nested_* = trung bình 10 fold ngoài của nested CV (ước lượng chính, SD ddof=1); '
                            'flat_* = CV 5 fold x 5 lần lặp của cấu hình tốt nhất (dùng để chọn tham số, lạc quan hơn).',
        'nested_binary':nested_bin,'nested_multiclass':nested_multi,
        'benchmark_v4':{'conclusion':conclusion,'deploy_check':deploy,'deploy_variant':variant,
                        'deritis_ablation':{task:decision[task]['deritis_ablation'] for task in ['binary','multi']},
                        'info':decision['info'],
                        'deviations':['Đa lớp: vài cấu hình AdaBoost lỗi "worse than random" khi fit; nhận điểm NaN '
                                      '(xếp cuối) thay vì dừng lượt chạy, số lần lỗi ghi ở n_fit_failed.',
                                      'Biến thể triển khai nhị phân (hiệu chuẩn + ngưỡng F2) được đo và chọn sau khi '
                                      'thấy kết quả benchmark, theo luật ghi trong benchmark_deploy_check.py trước khi đo.']},
        'preprocessing_ablation':ablation,
        'dummy_baseline':{'cv':dummy_cv,'test_accuracy':accuracy_score(y.iloc[test_idx],dummy_pred),'test_recall':recall_score(y.iloc[test_idx],dummy_pred,zero_division=0)},
        'rf_comparator_importances':importances,'input_observed_ranges':input_ranges,
        'alt_ast_pearson':float(X.ALT.corr(X.AST)),
        'versions':{'python':platform.python_version(),'scikit-learn':sklearn.__version__,'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,'imbalanced-learn':imblearn.__version__},
        'limitations':['615 observations from one public dataset; no external validation.',
                       'Existing test split was viewed in prior study versions; test estimates are descriptive.',
                       'Nested CV evaluates the declared selection procedure on train, not all prior human design decisions.',
                       'Rare multiclass support makes class-specific estimates uncertain.',
                       'Binary probabilities are sigmoid-calibrated on train (nested Brier about 0.024); they are not '
                       'clinical risk estimates and do not establish diagnosis or donor eligibility. Multiclass forest '
                       'probabilities are not calibrated.']}
    joblib.dump({'pipeline':binary,'feature_names':FEATURES,'run_id':run_id,'class_names':['Blood Donor','Other categories']},models/'best_model_binary.pkl')
    joblib.dump({'pipeline':multi,'feature_names':FEATURES,'run_id':run_id,'class_names':DISPLAY_NAMES},models/'best_model_multiclass.pkl')
    metadata['artifact_sha256']={name:sha256(models/name) for name in ['best_model_binary.pkl','best_model_multiclass.pkl']}
    save_json(models/'model_metadata.json',metadata)
    save_json(results/'study_results.json',metadata)
    pd.DataFrame(rows).to_csv(results/'binary_cv_comparison.csv',index=False)
    pd.DataFrame(multi_rows).to_csv(results/'multiclass_cv_comparison.csv',index=False)
    pd.DataFrame(ablation['rows']).to_csv(results/'preprocessing_ablation.csv',index=False)
    plot_results(raw,X,y,metrics,multi_metrics,y.iloc[test_idx],prob,importances,figs)
    if metadata['best_binary_model']=='Decision Tree':
        fig=plt.figure(figsize=(18,8));plot_tree(binary.named_steps['clf'],feature_names=FEATURES,class_names=['Blood Donor','Other'],filled=True,max_depth=3,fontsize=8);plt.tight_layout();plt.savefig(figs/'selected_tree.png',dpi=180);plt.close()
    save_json(results/'comparison_before_after.json',{'previous':before.get('metrics_test',{}), 'previous_multiclass':before.get('multiclass_metrics',{}),
         'previous_repeated_cv':before.get('metrics_repeated_cv',{}),
         'pre_v4_run_id':before_main.get('run_id'),'pre_v4':before_main.get('metrics_test',{}),
         'pre_v4_multiclass':before_main.get('multiclass_metrics',{}),
         'current':metrics,'current_multiclass':multi_metrics,
         'caution':'Same fixed test splits; pipelines and tuning differ. Test sizes are small (16 positives); not paired significance tests.'})
    print('FINAL',metadata['best_binary_model'],'threshold',threshold,clean(metrics),flush=True)
    print('FINAL MULTI',metadata['best_multiclass_model'],clean(multi_metrics),flush=True)


def publish_study(staging, destination):
    """Commit only after training, metrics, serialization and plotting succeed.

    Files are atomically replaced individually; metadata is replaced last so an
    application encountering a concurrent publication rejects a mixed pair by
    checksum instead of silently using it. This is not a multi-file transaction.
    """
    files=sorted(path for path in staging.rglob('*') if path.is_file())
    files.sort(key=lambda path:path.relative_to(staging).as_posix()=='Models/model_metadata.json')
    for source in files:
        target=destination/source.relative_to(staging)
        target.parent.mkdir(parents=True,exist_ok=True)
        os.replace(source,target)
    for name in OBSOLETE_RESULTS:
        (destination/'Results'/name).unlink(missing_ok=True)
    selected=destination/'Figures/selected_tree.png'
    metadata=json.loads((destination/'Models/model_metadata.json').read_text(encoding='utf-8'))
    if metadata['best_binary_model']!='Decision Tree':selected.unlink(missing_ok=True)


def main(argv=None):
    parser=argparse.ArgumentParser()
    parser.add_argument('--output-dir',type=Path,help='Write Models/Results/Figures under this folder; source CSV and benchmark results are read from the technical folder')
    args=parser.parse_args(argv)
    if hasattr(sys.stdout,'reconfigure'):sys.stdout.reconfigure(encoding='utf-8')
    destination=(args.output_dir or RUNTIME).resolve()
    if destination==Path(destination.anchor):raise ValueError('Choose a project subfolder, not a drive root')
    destination.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.da06_training_',dir=destination) as temp:
        staging=Path(temp)
        (staging/'Results').mkdir()
        for name in ['previous_metadata_reference.json','pre_v4_metadata_reference.json']:
            reference=RUNTIME/'Results'/name
            if reference.exists():shutil.copy2(reference,staging/'Results'/name)
        before=training_reference(staging/'Results',RUNTIME/'Models/model_metadata.json')
        before_main=main_version_reference(staging/'Results',RUNTIME/'Models/model_metadata.json')
        train_study(args,staging,before,before_main)
        publish_study(staging,destination)
    print('PASS complete study published:',destination,flush=True)
    print('Refresh analysis, numerical walkthrough, figures, tests and notebook before using this run in the report.',flush=True)


if __name__=='__main__': main()
