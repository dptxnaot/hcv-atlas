"""Quy trình v3 (bản chính đến 07/12/2026), giữ nguyên để benchmark_v4.py đo lại làm mốc so sánh.

Bản sao không sửa của family_specs() và make_pipeline() trong train_models.py trước khi chuyển sang v4.
Không dùng để huấn luyện mô hình triển khai.
"""
import warnings
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

# SVC probability remains supported in the pinned sklearn environment; suppress only its repeated deprecation notice.
warnings.filterwarnings('ignore', message=r'.*probability.*deprecated.*', category=FutureWarning, module=r'sklearn\.svm\._base')
SEED = 42


def family_specs():
    return {
        'Logistic Regression': (LogisticRegression(max_iter=3000, random_state=SEED),
            {'clf__C': [.1, 1, 10], 'clf__class_weight': [None, 'balanced']}),
        'Decision Tree': (DecisionTreeClassifier(random_state=SEED),
            {'clf__max_depth': [3, 5, None], 'clf__min_samples_leaf': [1, 3], 'clf__class_weight': [None, 'balanced']}),
        'Gaussian Naive Bayes': (GaussianNB(), {'clf__var_smoothing': [1e-9, 1e-7, 1e-5]}),
        'K-Nearest Neighbors': (KNeighborsClassifier(), {'clf__n_neighbors': [3, 5, 9, 15], 'clf__weights': ['uniform', 'distance']}),
        'Support Vector Machine': (SVC(kernel='rbf', probability=True, random_state=SEED),
            {'clf__C': [.5, 2, 8], 'clf__gamma': ['scale', .1], 'clf__class_weight': [None, 'balanced']}),
        'Random Forest': (RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=1),
            {'clf__max_depth': [5, None], 'clf__min_samples_leaf': [1, 3], 'clf__class_weight': [None, 'balanced']})}


def make_pipeline(name, classifier):
    scaler = StandardScaler() if name in ['Logistic Regression', 'K-Nearest Neighbors', 'Support Vector Machine'] else 'passthrough'
    return Pipeline([('imputer', SimpleImputer(strategy='median')), ('scaler', scaler), ('clf', clone(classifier))])
