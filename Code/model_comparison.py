"""Is the gap between algorithms real? Post-selection analysis of the saved v4 nested CV; never changes the models.

Uses the outer-fold scores saved by Code/benchmark_v4.py (Results/benchmark_v4/nested_rows_*.csv): ten families,
each re-tuned inside every outer training part, scored on the same ten outer folds (5-fold x 2 repeats), so gaps
are compared fold by fold (paired). Reports, against the family with the highest nested mean:
  * folds won out of 10,
  * paired t-test, naive and with the Nadeau-Bengio (2003) correction (variance x (1/J + n_test/n_train),
    n_test/n_train = 1/4): outer training parts overlap, so the naive test is too optimistic,
  * the one-standard-error band (SE = sample std / sqrt(J) of the selected family),
plus a Friedman test and mean ranks over the ten families (Demsar 2006). Repeated folds are not independent,
so the Friedman p-value is descriptive. The binary deployed pipeline (calibrated SVM + F2 threshold,
Results/benchmark_v4/kiem_pipeline_trien_khai_binary.csv) is shown as an extra row, outside the Friedman test.
The selection rule itself (pre-registered in Results/benchmark_v4/GIAO_THUC.md) is not changed.
"""
import json
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from scipy import stats
from project_core import RUNTIME

FAMILIES = ['Gaussian Naive Bayes', 'Logistic Regression', 'K-Nearest Neighbors', 'Decision Tree',
            'Support Vector Machine', 'Bagging (Decision Tree)', 'Random Forest', 'AdaBoost',
            'Gradient Boosting', 'Soft Voting (LR+SVM+RF)']
TASKS = {'binary': ('f2', 'F2', 'binary_cv_comparison.csv'),
         'multi': ('macro_f1', 'Macro-F1', 'multiclass_cv_comparison.csv')}
DEPLOYED = 'SVM triển khai (hiệu chuẩn + ngưỡng F2)'
TEST_TRAIN_RATIO = 1 / 4
ALPHA = 0.05
SHORT = {'Gaussian Naive Bayes': 'Naive Bayes', 'Logistic Regression': 'Logistic Reg.', 'K-Nearest Neighbors': 'KNN',
         'Decision Tree': 'Decision Tree', 'Support Vector Machine': 'SVM', 'Bagging (Decision Tree)': 'Bagging',
         'Random Forest': 'Random Forest', 'AdaBoost': 'AdaBoost', 'Gradient Boosting': 'Gradient Boosting',
         'Soft Voting (LR+SVM+RF)': 'Soft Voting', DEPLOYED: 'SVM triển khai'}


def fold_scores(task, results=None):
    """Outer fold x family table of the primary score (default decision threshold of each family)."""
    results = results or RUNTIME / 'Results'
    metric, _, summary = TASKS[task]
    rows = pd.read_csv(results / 'benchmark_v4' / f'nested_rows_{task}.csv')
    rows = rows[rows.candidate.isin(FAMILIES)]
    folds = rows.pivot(index='fold', columns='candidate', values=metric)[FAMILIES]
    folds.index = pd.RangeIndex(1, len(folds) + 1, name='Fold')
    if len(folds) != 10 or folds.isna().any().any():
        raise ValueError(f'{task}: expected ten complete outer folds for every family')
    saved = pd.read_csv(results / summary).set_index('model')[f'nested_{metric}']
    np.testing.assert_allclose(folds.mean().sort_index(), saved.sort_index(), rtol=1e-12)
    return folds


def deployed_scores(results=None):
    """Outer-fold F2 of the deployed binary pipeline, on the same ten folds."""
    results = results or RUNTIME / 'Results'
    d = pd.read_csv(results / 'benchmark_v4' / 'kiem_pipeline_trien_khai_binary.csv').sort_values('fold')
    return pd.Series(d.thr_f2.to_numpy(), index=pd.RangeIndex(1, len(d) + 1, name='Fold'), name=DEPLOYED)


def corrected_paired_ttest(a, b, test_train_ratio):
    """Two-sided paired t-test on fold differences a-b, naive and Nadeau-Bengio corrected."""
    d = np.asarray(a, float) - np.asarray(b, float)
    k, var = len(d), d.var(ddof=1)
    if var == 0:
        return float(d.mean()), 1.0, 1.0
    t_naive = d.mean() / np.sqrt(var / k)
    t_corrected = d.mean() / np.sqrt((1 / k + test_train_ratio) * var)
    p = lambda t: float(2 * stats.t.sf(abs(t), k - 1))
    return float(d.mean()), p(t_naive), p(t_corrected)


def compare(folds, extra=None):
    """Every family against the one with the highest nested mean (first in FAMILIES order on a tie)."""
    k = len(folds)
    means = folds.mean()
    best = means[means == means.max()].index[0]
    se = folds[best].std(ddof=1) / np.sqrt(k)
    ranks = folds.rank(axis=1, ascending=False).mean()
    rows = []
    for family in means.sort_values(ascending=False, kind='stable').index:
        row = {'model': family, 'mean': float(means[family]), 'std': float(folds[family].std(ddof=1)),
               'mean_rank': float(ranks[family]), 'within_1se': bool(means[family] >= means[best] - se)}
        if family != best:
            gap, p_naive, p_corr = corrected_paired_ttest(folds[best], folds[family], TEST_TRAIN_RATIO)
            row.update(gap=gap, folds_won_by_selected=int((folds[best] > folds[family]).sum()),
                       p_naive=p_naive, p_corrected=p_corr, significant=p_corr < ALPHA)
        rows.append(row)
    result = {'selected': best, 'k': k, 'se': float(se), 'one_se_threshold': float(means[best] - se),
              'friedman_p': float(stats.friedmanchisquare(*[folds[c] for c in folds]).pvalue), 'rows': rows}
    if extra is not None:
        gap, p_naive, p_corr = corrected_paired_ttest(extra, folds[best], TEST_TRAIN_RATIO)
        result['deployed'] = {'model': extra.name, 'mean': float(extra.mean()), 'std': float(extra.std(ddof=1)),
                              'gain_over_selected': gap, 'folds_better': int((extra > folds[best]).sum()),
                              'folds_worse': int((extra < folds[best]).sum()), 'p_naive': p_naive, 'p_corrected': p_corr}
    return result


def plot(results, path):
    """Fold dots and means per family, both tasks; saves to path and returns the figure."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 8))
    for ax, task in zip(axes, TASKS):
        folds, summary = results[task]
        table = folds.copy()
        order = [r['model'] for r in summary['rows']][::-1]
        if 'deployed' in summary:
            table[DEPLOYED] = deployed_scores()
            order.append(DEPLOYED)
        ax.axvspan(summary['one_se_threshold'], folds[summary['selected']].mean(), color='#99F6E4', alpha=.45,
                   label='Vùng 1-SE (ngang mô hình đứng đầu)')
        rank = {r['model']: r['mean_rank'] for r in summary['rows']}
        labels = []
        for y, family in enumerate(order):
            colour = '#B45309' if family == DEPLOYED else '#0F766E' if family == summary['selected'] else '#64748B'
            ax.scatter(table[family], [y] * len(table), s=36, color=colour, alpha=.4)
            ax.scatter(table[family].mean(), y, s=140, marker='D', color=colour, zorder=3)
            labels.append(SHORT[family] + (f"\nhạng TB {rank[family]:.1f}".replace('.', ',') if family in rank else '\n(ngoài Friedman)'))
        ax.set_yticks(range(len(order)), labels, fontsize=12)
        ax.tick_params(axis='x', labelsize=12)
        ax.set_xlabel(f'{TASKS[task][1]} trên 10 fold ngoài (chấm) và trung bình (hình thoi)', fontsize=13)
        ax.set_title(f"{'Nhị phân' if task == 'binary' else 'Đa lớp'}: Friedman p = {summary['friedman_p']:.4f}".replace('.', ','), fontsize=15)
        ax.grid(axis='x', alpha=.3)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=1, frameon=False, bbox_to_anchor=(.5, -.03), fontsize=12)
    fig.tight_layout(rect=(0, .04, 1, 1)); fig.savefig(path, dpi=150, bbox_inches='tight')
    return fig


def main():
    matplotlib.use('Agg')   # only for the script; the notebook keeps its inline backend
    results = {}
    for task in TASKS:
        folds = fold_scores(task)
        results[task] = (folds, compare(folds, deployed_scores() if task == 'binary' else None))
    for task, (folds, summary) in results.items():
        print(f"{task}: highest nested mean {summary['selected']}, Friedman p={summary['friedman_p']:.4f}, "
              f"1-SE threshold={summary['one_se_threshold']:.4f}")
        for r in summary['rows']:
            extra = (f" gap={r['gap']:.4f} won={r['folds_won_by_selected']}/{summary['k']} "
                     f"p_naive={r['p_naive']:.3f} p_corr={r['p_corrected']:.3f}") if 'gap' in r else ' (selected)'
            print(f"  {r['model']:<24} mean={r['mean']:.4f} rank={r['mean_rank']:.1f} 1SE={r['within_1se']}{extra}")
        if 'deployed' in summary:
            d = summary['deployed']
            print(f"  {d['model']}: mean={d['mean']:.4f} gain={d['gain_over_selected']:+.4f} "
                  f"better/worse folds={d['folds_better']}/{d['folds_worse']} p_corr={d['p_corrected']:.3f}")
    plt.close(plot(results, RUNTIME / 'Figures' / 'Slide' / 's3_7_kiem_dinh_chenh_lech.png'))
    report = {'scope': 'Post-selection analysis of saved v4 nested-CV outer-fold scores (train only); '
                       'selection rule and models unchanged.',
              'method': 'Paired outer-fold differences (10 folds = 5-fold x 2 repeats); Nadeau-Bengio corrected t-test '
                        '(n_test/n_train = 1/4); one-SE band with sample std; Friedman test over ten families '
                        '(descriptive, repeated folds are not independent).',
              'alpha': ALPHA,
              'tasks': {task: {**summary, 'fold_scores': folds.to_dict(orient='list')} for task, (folds, summary) in results.items()}}
    (RUNTIME / 'Results' / 'model_significance.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Saved Results/model_significance.json and Figures/Slide/s3_7_kiem_dinh_chenh_lech.png')


if __name__ == '__main__':
    main()
