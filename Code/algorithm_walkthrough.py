"""Numerical explanations of six taught model families for DA06.

Run from any folder with Python 3.12 and Code/requirements.txt installed.
Only Results/algorithm_walkthrough.json is written. The deployed SVM and
Random Forest are loaded unchanged; four small explanatory baselines are
fitted in memory on the saved binary TRAIN indices only. There is no model
selection, test scoring, threshold search, or persistence of those baselines.
"""
from datetime import datetime, timezone
import hashlib
import inspect
import json
import platform
import sys
from time import perf_counter
import warnings

# Keep standalone explanations from creating bytecode beside shared sources.
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import sklearn
from scipy.special import expit, logsumexp
from sklearn.calibration import _SigmoidCalibration
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PowerTransformer
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from project_core import (RUNTIME, FEATURES, PRESETS, CLASS_NAMES, load_artifacts,
                          load_dataset, validate_input, classifier_parts)
from study_validation import load_verified_study


def plain(value):
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return plain(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        raise ValueError('A nonfinite number cannot be exported as JSON')
    return value


def fingerprints(paths):
    return {p.relative_to(RUNTIME).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in paths}


def gini(labels):
    labels = np.asarray(labels, dtype=int)
    if not len(labels):
        return 0.0
    probabilities = np.bincount(labels, minlength=2) / len(labels)
    return float(1 - np.dot(probabilities, probabilities))


def split_gini(values, labels, threshold):
    labels = np.asarray(labels, dtype=int)
    left = np.asarray(values) <= threshold
    weighted = (left.sum() * gini(labels[left]) +
                (~left).sum() * gini(labels[~left])) / len(labels)
    return {'threshold': float(threshold),
            'left_class_counts': np.bincount(labels[left], minlength=2),
            'right_class_counts': np.bincount(labels[~left], minlength=2),
            'left_gini': gini(labels[left]), 'right_gini': gini(labels[~left]),
            'weighted_child_gini': float(weighted),
            'gain': float(gini(labels) - weighted)}


def toy_gini():
    # Same illustrative six records as Table 2.3 of the supplied report.
    values = np.array([25, 30, 35, 70, 85, 110], dtype=float)
    labels = np.array([0, 0, 1, 1, 1, 1])
    a, b = split_gini(values, labels, 50), split_gini(values, labels, 32.5)
    np.testing.assert_allclose([gini(labels), a['gain'], b['gain']],
                               [4 / 9, 2 / 9, 4 / 9], atol=1e-12)
    return {'scope': 'Invented teaching records from report Table 2.3; not six patient records.',
            'feature': 'ALT', 'values': values, 'labels': labels,
            'root_gini': gini(labels), 'candidate_splits': [a, b],
            'hand_steps': [
                'Có 2 mẫu nhãn 0 và 4 mẫu nhãn 1: Gini = 1 - (2/6)^2 - (4/6)^2 = 4/9.',
                'ALT <= 50: trái [0,0,1], phải [1,1,1]; Gini sau chia = 2/9, gain = 2/9.',
                'ALT <= 32.5: trái [0,0], phải [1,1,1,1]; Gini sau chia = 0, gain = 4/9.',
                'Chọn 32.5 trong hai ngưỡng đang xét vì giảm Gini nhiều hơn.',
                'Đây là cây phân loại dùng Gini. Cây hồi quy trong tài liệu học dùng sai số bình phương/MSE; hai tiêu chí khác nhau.']}


def baseline(classifier, scale):
    return Pipeline([('imputer', SimpleImputer(strategy='median')),
                     ('scaler', StandardScaler() if scale else 'passthrough'),
                     ('clf', classifier)])


def transformed_details(pipe, record, train, check_training_statistics):
    imputer = pipe.named_steps['imputer']
    if check_training_statistics:
        np.testing.assert_allclose(imputer.statistics_, train.median().to_numpy(),
                                   rtol=1e-12, atol=1e-12)
    imputed = imputer.transform(record)[0]
    scaler = pipe.named_steps['scaler']
    rows = [{'feature': feature, 'input': float(record.iloc[0][feature]),
             'train_median': float(imputer.statistics_[i]), 'after_imputation': float(imputed[i])}
            for i, feature in enumerate(FEATURES)]
    if isinstance(scaler, str):
        for row in rows:
            row['classifier_input'] = row['after_imputation']
        return {'scaled': False, 'features': rows, 'rule': 'median learned on train; no scaling for this classifier'}
    train_imputed = imputer.transform(train)
    if isinstance(scaler, StandardScaler):
        blocks = [(scaler, list(range(len(FEATURES))))]
    else:   # ColumnTransformer: continuous columns first, then Sex
        blocks = [(scaler.named_transformers_[name], columns) for name, columns in
                  [(n, c) for n, _, c in scaler.transformers_ if n != 'remainder']]
    manual = []
    for step, columns in blocks:
        values = imputed[columns]
        if isinstance(step, PowerTransformer):
            powered = np.array([yeo_johnson(v, lam) for v, lam in zip(values, step.lambdas_)])
            mean, scale = step._scaler.mean_, step._scaler.scale_
            if check_training_statistics:
                train_powered = np.array([[yeo_johnson(v, lam) for v, lam in zip(r, step.lambdas_)]
                                          for r in train_imputed[:, columns]])
                np.testing.assert_allclose(mean, train_powered.mean(axis=0), rtol=1e-10, atol=1e-10)
        else:
            powered, mean, scale = values, step.mean_, step.scale_
            if check_training_statistics:
                np.testing.assert_allclose(mean, train_imputed[:, columns].mean(axis=0), rtol=1e-12, atol=1e-12)
        z = (powered - mean) / scale
        for k, column in enumerate(columns):
            row = rows[column]
            if isinstance(step, PowerTransformer):
                row.update(yeo_johnson_lambda=float(step.lambdas_[k]), after_yeo_johnson=float(powered[k]))
            row.update(train_mean=float(mean[k]), train_scale_ddof0=float(scale[k]), classifier_input=float(z[k]),
                       classifier_input_position=len(manual) + k)
        manual.extend(z)
    np.testing.assert_allclose(manual, pipe[:-1].transform(record)[0], rtol=1e-12, atol=1e-12)
    power = any(isinstance(step, PowerTransformer) for step, _ in blocks)
    return {'scaled': True, 'features': rows,
            'rule': ('median learned on train; Yeo-Johnson with train lambda, then z=(value-train_mean)/train_scale; '
                     'Sex only standardized; continuous columns come first, Sex last' if power else
                     'median learned on train; z=(x_imputed-train_mean)/train_scale')}


def logistic_walkthrough(pipe, record):
    classifier = pipe.named_steps['clf']
    x = pipe[:-1].transform(record)[0]
    contributions = classifier.coef_[0] * x
    z = float(contributions.sum() + classifier.intercept_[0])
    probability = float(expit(z))
    expected = pipe.predict_proba(record)[0]
    np.testing.assert_allclose(z, pipe.decision_function(record)[0], atol=1e-11)
    np.testing.assert_allclose([1 - probability, probability], expected, atol=1e-11)
    prediction = int(classifier.classes_[int(z > 0)])
    assert prediction == int(pipe.predict(record)[0])
    return {'role': 'Fixed explanatory binary baseline fitted on binary_train only; not deployed.',
            'parameters': {'C': classifier.C, 'class_weight': classifier.class_weight},
            'intercept': float(classifier.intercept_[0]), 'z': z,
            'feature_contributions': [{'feature': f, 'coefficient': float(w),
                                      'transformed_input': float(v), 'contribution': float(c)}
                                     for f, w, v, c in zip(FEATURES, classifier.coef_[0], x, contributions)],
            'manual_probability': [1 - probability, probability],
            'pipeline_probability': expected, 'predicted_label': prediction,
            'hand_steps': ['Điền khuyết và chuẩn hóa bằng thống kê chỉ học từ binary_train.',
                           f'z = b + tổng(w_j*x_j) = {z:.10f}.',
                           f'P(y=1|x) = 1/(1+exp(-z)) = {probability:.10f}.',
                           f'Logistic nhị phân dùng dấu của z để ra nhãn {prediction}; kết quả khớp pipeline.']}


def gaussian_walkthrough(pipe, record):
    classifier = pipe.named_steps['clf']
    x = pipe[:-1].transform(record)[0]
    variances = classifier.var_
    log_density = -.5 * (np.log(2 * np.pi * variances) +
                         (x[None, :] - classifier.theta_) ** 2 / variances)
    joint_log = np.log(classifier.class_prior_) + log_density.sum(axis=1)
    manual = np.exp(joint_log - logsumexp(joint_log))
    np.testing.assert_allclose(manual, pipe.predict_proba(record)[0], atol=1e-11)
    prediction = int(classifier.classes_[np.argmax(joint_log)])
    assert prediction == int(pipe.predict(record)[0])
    return {'role': 'Fixed explanatory binary baseline fitted on binary_train only; not deployed.',
            'class_prior': classifier.class_prior_, 'epsilon_added_to_variance': float(classifier.epsilon_),
            'per_class': [{'label': int(label), 'log_prior': float(np.log(classifier.class_prior_[i])),
                           'joint_log_likelihood': float(joint_log[i]),
                           'features': [{'feature': f, 'class_mean': float(mu), 'class_variance': float(v),
                                         'log_density': float(d)}
                                        for f, mu, v, d in zip(FEATURES, classifier.theta_[i], variances[i], log_density[i])]}
                          for i, label in enumerate(classifier.classes_)],
            'manual_probability': manual, 'pipeline_probability': pipe.predict_proba(record)[0],
            'predicted_label': prediction,
            'hand_steps': ['Không chuẩn hóa trong baseline GaussianNB này; điền khuyết bằng median train.',
                           'Với mỗi lớp, cộng log(prior) và log mật độ Gaussian của từng đặc trưng.',
                           f'Joint log likelihood theo lớp 0/1: {joint_log.tolist()}.',
                           'Dùng logsumexp để chuẩn hóa sang xác suất mà không nhân các số rất nhỏ.',
                           f'Chọn lớp có joint log likelihood lớn nhất: {prediction}.',
                           'Giả định độc lập có điều kiện và Gaussian cho cả Sex nhị phân là giới hạn của baseline.']}


def knn_walkthrough(pipe, record, train, labels):
    classifier = pipe.named_steps['clf']
    train_z = pipe[:-1].transform(train)
    point = pipe[:-1].transform(record)[0]
    distances = np.linalg.norm(train_z - point, axis=1)
    manual_indices = np.argsort(distances, kind='stable')[:classifier.n_neighbors]
    library_distance, library_indices = classifier.kneighbors(point[None, :])
    np.testing.assert_allclose(np.sort(distances[manual_indices]), library_distance[0], atol=1e-11)
    counts = np.bincount(labels.iloc[manual_indices].to_numpy(dtype=int), minlength=2)
    probability = counts / classifier.n_neighbors
    np.testing.assert_allclose(probability, pipe.predict_proba(record)[0], atol=1e-12)
    prediction = int(classifier.classes_[np.argmax(counts)])
    assert prediction == int(pipe.predict(record)[0])
    sorted_distances = np.sort(distances)
    boundary_tie = bool(np.isclose(sorted_distances[classifier.n_neighbors - 1],
                                  sorted_distances[classifier.n_neighbors], rtol=0, atol=1e-12))
    return {'role': 'Fixed 5-neighbor uniform-vote binary baseline on binary_train only; not deployed.',
            'distance': 'Euclidean distance after train-fitted median imputation and StandardScaler',
            'neighbors': [{'rank': i + 1, 'source_index': int(train.index[j]),
                           'label': int(labels.iloc[j]), 'distance': float(distances[j])}
                          for i, j in enumerate(manual_indices)],
            'library_neighbor_source_indices': train.index[library_indices[0]].tolist(),
            'class_vote_counts': counts, 'manual_probability': probability,
            'pipeline_probability': pipe.predict_proba(record)[0], 'predicted_label': prediction,
            'distance_tie_at_k_boundary': boundary_tie,
            'tie_rule': 'Class-vote ties select the first/smallest sorted class (numpy argmax). '
                        'Five binary votes cannot tie. Manual distance ties preserve saved train order; '
                        'sklearn may order equal-distance neighbors differently. '
                        'Distance ties at the k boundary can change the selected subset; none occur here.'
                        if not boundary_tie else
                        'Class ties select the smallest class; equal-distance neighbors at the k boundary '
                        'depend on training order. The numerical probability is checked against sklearn.',
            'hand_steps': ['Chuẩn hóa cả hồ sơ B và 492 hồ sơ train bằng cùng scaler đã fit.',
                           'Tính d(x,x_i)=sqrt(tổng_j (x_j-x_ij)^2), sắp tăng và lấy 5 láng giềng.',
                           f'Số phiếu cho lớp 0/1: {counts.tolist()}; chia 5 ra xác suất {probability.tolist()}.',
                           f'Nhãn có nhiều phiếu hơn là {prediction}; không dùng hồ sơ test làm láng giềng.']}


def tree_walkthrough(pipe, record, train, labels):
    classifier = pipe.named_steps['clf']
    tree = classifier.tree_
    point = pipe[:-1].transform(record)[0]
    train_values = pipe[:-1].transform(train)
    target = labels.to_numpy(dtype=int)
    feature = int(tree.feature[0])
    root = split_gini(train_values[:, feature], target, tree.threshold[0])
    np.testing.assert_allclose(gini(target), tree.impurity[0], atol=1e-12)
    left, right = int(tree.children_left[0]), int(tree.children_right[0])
    np.testing.assert_allclose([root['left_gini'], root['right_gini']],
                               [tree.impurity[left], tree.impurity[right]], atol=1e-12)
    assert int(root['left_class_counts'].sum()) == int(tree.n_node_samples[left])
    assert int(root['right_class_counts'].sum()) == int(tree.n_node_samples[right])
    root['feature'] = FEATURES[feature]
    root['gini_before_split'] = gini(target)
    node = 0
    trace = []
    mask = np.ones(len(train), dtype=bool)
    while tree.children_left[node] != tree.children_right[node]:
        feature = int(tree.feature[node])
        threshold = float(tree.threshold[node])
        go_left = bool(point[feature] <= threshold)
        next_node = int(tree.children_left[node] if go_left else tree.children_right[node])
        trace.append({'node': node, 'feature': FEATURES[feature],
                      'input_value': float(point[feature]), 'threshold': threshold,
                      'rule': '<=' if go_left else '>', 'next_node': next_node})
        mask &= (train_values[:, feature] <= threshold) if go_left else (train_values[:, feature] > threshold)
        node = next_node
    counts = np.bincount(target[mask], minlength=2)
    manual = counts / counts.sum()
    np.testing.assert_allclose(manual, pipe.predict_proba(record)[0], atol=1e-12)
    assert int(classifier.apply(point[None, :])[0]) == node
    prediction = int(classifier.classes_[np.argmax(counts)])
    assert prediction == int(pipe.predict(record)[0])
    return {'role': 'Fixed max_depth=3 explanatory binary decision tree on binary_train only; not deployed.',
            'criterion': classifier.criterion, 'root_split': root, 'path': trace,
            'leaf_node': node, 'leaf_train_class_counts': counts,
            'manual_probability': manual, 'pipeline_probability': pipe.predict_proba(record)[0],
            'predicted_label': prediction,
            'hand_steps': [f'Gốc có {len(train)} mẫu train, Gini = {gini(target):.10f}.',
                           f'Ngưỡng gốc {root["feature"]} <= {root["threshold"]:.10f} giảm Gini {root["gain"]:.10f}.',
                           'Đi theo từng phép so sánh ghi trong path; độ sâu tối đa bằng 3.',
                           f'Lá {node} chứa số mẫu lớp 0/1 {counts.tolist()}; chia tổng mẫu lá ra xác suất.',
                           f'Dự đoán lớp {prediction}. Gini là tiêu chí phân loại, không phải MSE của cây hồi quy.']}


def yeo_johnson(x, lam):
    """Yeo-Johnson (2000) power transform of one value, the four cases of sklearn's PowerTransformer."""
    if x >= 0:
        return np.log1p(x) if abs(lam) < 1e-12 else ((x + 1) ** lam - 1) / lam
    return -np.log1p(-x) if abs(lam - 2) < 1e-12 else -((1 - x) ** (2 - lam) - 1) / (2 - lam)


def svm_walkthrough(pipe, record, train):
    parts = classifier_parts(pipe)
    classifier, calibrated, threshold = parts['base'], parts['calibrated'], parts['threshold']
    if classifier.__class__.__name__ != 'SVC' or classifier.kernel != 'rbf' or calibrated is None or threshold is None:
        raise ValueError('This walkthrough requires the saved calibrated binary SVC RBF with a fixed threshold; '
                         'update it after model selection changes.')
    pair = calibrated.calibrated_classifiers_[0]
    assert len(calibrated.calibrated_classifiers_) == 1 and len(pair.calibrators) == 1
    sigmoid = pair.calibrators[0]
    point = pipe[:-1].transform(record)[0]
    training_points = pipe[:-1].transform(train)
    gamma_from_train = 1 / (training_points.shape[1] * training_points.var())
    if classifier.gamma == 'scale':
        np.testing.assert_allclose(classifier._gamma, gamma_from_train, atol=1e-12)
    squared = np.square(classifier.support_vectors_ - point).sum(axis=1)
    kernels = np.exp(-classifier._gamma * squared)
    contributions = classifier.dual_coef_[0] * kernels
    margin = float(contributions.sum() + classifier.intercept_[0])
    library_margin = float(classifier.decision_function(point[None, :])[0])
    np.testing.assert_allclose(margin, library_margin, rtol=1e-10, atol=1e-10)
    a, b = float(sigmoid.a_), float(sigmoid.b_)
    probability = float(expit(-(a * margin + b)))
    library_probability = pipe.predict_proba(record)[0]
    np.testing.assert_allclose([1 - probability, probability], library_probability, rtol=0, atol=1e-12)
    prediction = int(pipe.predict(record)[0])
    assert probability != threshold, 'Exact threshold tie: defer to the library rule (>=).'
    assert prediction == int(probability >= threshold)
    # The same two formulas must reproduce predict_proba and predict on every saved training row.
    train_margin = classifier.decision_function(training_points)
    train_probability = expit(-(a * train_margin + b))
    train_gap = float(np.abs(train_probability - pipe.predict_proba(train)[:, 1]).max())
    assert train_gap < 1e-12, f'Sigmoid calibration differs from predict_proba by {train_gap}'
    assert (pipe.predict(train) == (train_probability >= threshold)).all()
    margin_at_half = -b / a
    margin_at_threshold = float(-(np.log(threshold / (1 - threshold)) + b) / a)
    order = np.argsort(-np.abs(contributions))[:10]
    return {'role': 'Actual saved deployed binary SVM (calibrated, fixed threshold); loaded unchanged, never refitted here.',
            'C': float(classifier.C), 'class_weight': classifier.class_weight,
            'fitted_class_weights': classifier.class_weight_,
            'gamma_parameter': classifier.gamma, 'gamma_fitted': float(classifier._gamma),
            'gamma_scale_from_training_variance': float(gamma_from_train),
            'support_vector_count': len(classifier.support_vectors_),
            'support_vectors_per_class': classifier.n_support_,
            'intercept': float(classifier.intercept_[0]),
            'dual_kernel_sum': float(contributions.sum()),
            'manual_margin': margin, 'library_margin': library_margin,
            'calibration': {'method': 'sigmoid (Platt), fitted on 5-fold out-of-fold SVC margins of binary_train',
                            'a': a, 'b': b, 'formula': 'P(y=1) = 1/(1+exp(a*f(x)+b))'},
            'manual_probability': [1 - probability, probability], 'pipeline_probability': library_probability,
            'decision_threshold': threshold, 'predicted_label': prediction,
            'margin_where_probability_is_half': margin_at_half,
            'margin_where_probability_equals_threshold': margin_at_threshold,
            'train_probability_check': {'rows': len(train), 'max_abs_manual_minus_predict_proba': train_gap,
                                        'labels_equal_probability_at_least_threshold': True},
            'largest_absolute_support_contributions': [
                {'support_vector_position': int(i),
                 'source_index': int(train.index[classifier.support_[i]]),
                 'dual_coefficient': float(classifier.dual_coef_[0, i]),
                 'squared_distance': float(squared[i]), 'rbf_kernel': float(kernels[i]),
                 'margin_contribution': float(contributions[i])} for i in order],
            'hand_steps': ['Dùng imputer và phép biến đổi (Yeo-Johnson + chuẩn hóa) của SVM đã lưu; không fit với hồ sơ nhập.',
                           f'K(s_i,x) = exp(-gamma*||s_i-x||^2), gamma = {classifier._gamma:.10f}.',
                           f'f(x) = tổng(dual_coef_i*K_i) + b0 = {margin:.10f}; khớp decision_function của SVC.',
                           f'Hiệu chuẩn sigmoid (Platt): P(y=1) = 1/(1+exp(a*f(x)+b)), a = {a:.10f}, b = {b:.10f}; '
                           f'ra {probability:.10f}, khớp predict_proba. a, b học trên điểm f(x) ngoài fold (CV 5 fold) của train.',
                           f'Ngưỡng quyết định t = {threshold:.10f} (tối ưu F2 bằng CV trên train): nhãn 1 khi P >= t. '
                           f'P = t tại f(x) = {margin_at_threshold:.10f}; P = 0,5 tại f(x) = {margin_at_half:.10f}.',
                           f'P = {probability:.10f} {">=" if prediction else "<"} t nên nhãn = {prediction}; nhãn và xác suất luôn khớp nhau '
                           f'(kiểm tra trên cả {len(train)} hồ sơ train).',
                           'Ví dụ trình bày cách tính đầu ra, không tự kiểm chứng xác suất thành nguy cơ y khoa.']}


def forest_walkthrough(pipe, record):
    classifier = pipe.named_steps['clf']
    if classifier.__class__.__name__ != 'RandomForestClassifier':
        raise ValueError('This walkthrough requires the saved multiclass Random Forest.')
    point = pipe[:-1].transform(record)
    per_tree = np.stack([tree.predict_proba(point)[0] for tree in classifier.estimators_])
    mean_probability = per_tree.mean(axis=0)
    library = pipe.predict_proba(record)[0]
    np.testing.assert_allclose(mean_probability, library, rtol=1e-12, atol=1e-12)
    prediction = int(classifier.classes_[np.argmax(mean_probability)])
    assert prediction == int(pipe.predict(record)[0])
    votes = np.bincount(np.argmax(per_tree, axis=1), minlength=len(classifier.classes_))
    hard_winner = int(classifier.classes_[np.argmax(votes)])
    return {'role': 'Actual saved deployed multiclass Random Forest; loaded unchanged, never refitted here.',
            'n_estimators': len(classifier.estimators_), 'classes': classifier.classes_,
            'class_names': CLASS_NAMES,
            'per_tree_probability': per_tree, 'manual_mean_probability': mean_probability,
            'pipeline_probability': library, 'predicted_label': prediction,
            'hard_vote_counts_for_comparison_only': votes, 'hard_vote_winner': hard_winner,
            'hard_vote_winner_equals_forest_prediction': hard_winner == prediction,
            'tie_rule': 'numpy argmax chooses the first class on an exact probability tie.',
            'hand_steps': [f'Mỗi cây xuất một vector xác suất 5 lớp; có {len(per_tree)} cây đã lưu.',
                           'Cộng các vector rồi chia số cây, tương đương trung bình xác suất từ các lá.',
                           f'Xác suất trung bình = {mean_probability.tolist()}.',
                           f'Chọn argmax: lớp {prediction} ({CLASS_NAMES[prediction]}).',
                           f'Phiếu cứng từng cây = {votes.tolist()}; chỉ dùng đối chiếu, forest thực dùng trung bình xác suất.',
                           'RF phân loại vận dụng ensemble của tài liệu RF hồi quy; đầu ra xác suất/lớp khác trung bình giá trị hồi quy.']}


def main():
    started = perf_counter()
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    warnings.filterwarnings('ignore', message=r'.*probability.*deprecated.*',
                            category=FutureWarning, module=r'sklearn\.svm\._base')
    protected = [RUNTIME / 'Data/HepatitisCdata.csv', RUNTIME / 'Models/model_metadata.json',
                 RUNTIME / 'Models/best_model_binary.pkl', RUNTIME / 'Models/best_model_multiclass.pkl',
                 RUNTIME / 'Results/split_indices.json']
    before = fingerprints(protected)
    binary, multi, metadata = load_artifacts()
    assert before['Data/HepatitisCdata.csv'] == metadata['dataset_sha256']
    for name, expected in metadata['artifact_sha256'].items():
        assert before['Models/' + name] == expected
    _, X, y, _, split = load_verified_study(metadata)
    train_indices = np.array(split['binary_train'], dtype=int)
    test_indices = np.array(split['binary_test'], dtype=int)
    assert len(train_indices) == len(set(train_indices))
    assert len(test_indices) == len(set(test_indices))
    assert not set(train_indices) & set(test_indices)
    assert set(train_indices) | set(test_indices) == set(range(len(X)))
    train, target = X.iloc[train_indices], y.iloc[train_indices]
    record = validate_input(pd.DataFrame([PRESETS['Hồ sơ B']], columns=FEATURES))
    explanatory = {
        'logistic_regression': baseline(LogisticRegression(C=1., max_iter=3000, random_state=42), True),
        'gaussian_naive_bayes': baseline(GaussianNB(var_smoothing=1e-9), False),
        'knn': baseline(KNeighborsClassifier(n_neighbors=5, weights='uniform', p=2), True),
        'decision_tree': baseline(DecisionTreeClassifier(max_depth=3, criterion='gini', random_state=42), False)}
    with threadpool_limits(limits=1):
        for pipe in explanatory.values():
            pipe.fit(train, target)
        explanations = {
            'logistic_regression': logistic_walkthrough(explanatory['logistic_regression'], record),
            'gaussian_naive_bayes': gaussian_walkthrough(explanatory['gaussian_naive_bayes'], record),
            'knn': knn_walkthrough(explanatory['knn'], record, train, target),
            'decision_tree': tree_walkthrough(explanatory['decision_tree'], record, train, target),
            'svm': svm_walkthrough(binary['pipeline'], record, train),
            'random_forest': forest_walkthrough(multi['pipeline'], record)}
    preprocessed = {name: transformed_details(pipe, record, train, True)
                    for name, pipe in explanatory.items()}
    preprocessed['svm'] = transformed_details(binary['pipeline'], record, train, True)
    multiclass_train = X.iloc[split['multiclass_train']]
    preprocessed['random_forest'] = transformed_details(multi['pipeline'], record, multiclass_train, True)
    missing_record = record.copy()
    missing_record.loc[0, 'ALT'] = np.nan
    alt_position = FEATURES.index('ALT')
    filled_alt = float(binary['pipeline'].named_steps['imputer'].transform(missing_record)[0, alt_position])
    np.testing.assert_allclose(filled_alt, train.ALT.median(), atol=1e-12)
    after = fingerprints(protected)
    assert before == after, 'Protected dataset, model, metadata or split changed'
    result = {'status': 'PASS', 'created_at_utc': datetime.now(timezone.utc).isoformat(),
              'elapsed_seconds': perf_counter() - started,
              'run_id': metadata['run_id'], 'artifact_sha256': metadata['artifact_sha256'],
              'protected_file_sha256_before': before, 'protected_file_sha256_after': after,
              'versions': {'python': platform.python_version(), 'sklearn': sklearn.__version__,
                           'numpy': np.__version__, 'pandas': pd.__version__},
              'implementation_references': [
                  {'symbol': method.__qualname__, 'local_source_file': inspect.getsourcefile(method),
                   'source_start_line': inspect.getsourcelines(method)[1]}
                  for method in [LogisticRegression._predict_proba_lr, GaussianNB._joint_log_likelihood,
                                 KNeighborsClassifier.predict_proba, DecisionTreeClassifier.predict_proba,
                                 type(classifier_parts(binary['pipeline'])['base']).decision_function,
                                 _SigmoidCalibration.predict,
                                 type(multi['pipeline'].named_steps['clf']).predict_proba]],
              'scope': 'Numerical teaching walkthrough. Four baselines are fitted only in memory on saved '
                       'binary_train, without CV/tuning/test evaluation. Saved deployment models are unchanged. '
                       'Preset B is synthetic and has no verified patient label. This is not new evidence of accuracy.',
              'fit_scope': {'explanatory_baseline_train_indices': train_indices,
                            'n_train': len(train), 'class_counts': target.value_counts().sort_index().to_dict(),
                            'test_rows_used_for_fit_or_explanation_neighbors': 0,
                            'deployed_models_refitted': False},
              'input_profile': 'Hồ sơ B', 'input': record.iloc[0].to_dict(),
              'preprocessing': preprocessed,
              'missing_ALT_example': {'input_ALT': None, 'filled_ALT': filled_alt,
                                      'source': 'median of saved binary_train, from the deployed SVM imputer'},
              'algorithms': explanations, 'toy_gini': toy_gini(),
              'checks': ['Dataset SHA-256 equals model metadata and model checksums validated before loading.',
                         'Saved binary train/test indices are distinct, disjoint and cover all data.',
                         'Four explanatory baselines fit only binary_train, with no tuning or test scoring.',
                         'Every imputer median equals its own saved training split median.',
                         'Manual standardization equals each fitted pipeline transform.',
                         'Logistic dot product, sigmoid and predicted class equal sklearn.',
                         'Gaussian log density and logsumexp probabilities equal sklearn.',
                         'Manual Euclidean neighbors and uniform votes equal sklearn.',
                         'Decision tree root Gini/gain, path, leaf counts and probabilities equal sklearn.',
                         'Saved SVM RBF dual sum equals the SVC decision_function.',
                         'Manual Yeo-Johnson plus standardization equals the saved scaler transform.',
                         'Saved sigmoid calibration 1/(1+exp(a*f+b)) equals predict_proba, and label = P >= threshold, on preset B '
                         'and on every binary_train row.',
                         'Saved RF mean per-tree probability and argmax equal forest inference.',
                         'Toy Gini example matches report Table 2.3 by arithmetic.',
                         'Original data, two models, metadata and split SHA-256 values are unchanged.']}
    destination = RUNTIME / 'Results/algorithm_walkthrough.json'
    payload = json.dumps(plain(result), ensure_ascii=False, indent=2, allow_nan=False)
    # The single generated JSON is the only intentional filesystem output.
    destination.write_text(payload + '\n', encoding='utf-8')
    print('PASS six numerical algorithm walkthroughs; output:', destination)
    print('No deployed model retraining or test evaluation; original data/models/metadata/split unchanged.')
    for name, explanation in explanations.items():
        print(name, 'label=', explanation['predicted_label'],
              'probability=', plain(explanation['pipeline_probability']))
    print('SVM margin:', explanations['svm']['manual_margin'])
    print('SVM calibrated P(y=1):', explanations['svm']['manual_probability'][1],
          '| threshold:', explanations['svm']['decision_threshold'],
          '| train rows max gap to predict_proba:',
          explanations['svm']['train_probability_check']['max_abs_manual_minus_predict_proba'])
    print('Decision tree root:', plain(explanations['decision_tree']['root_split']))
    print('Completed in', round(result['elapsed_seconds'], 3), 'seconds.')


if __name__ == '__main__':
    main()
