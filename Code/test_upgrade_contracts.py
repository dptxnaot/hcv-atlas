"""Regression cases for failures reproduced during the 2026-11-06 upgrade."""
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
import copy
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
import warnings
import joblib
import numpy as np
import pandas as pd

from project_core import RUNTIME, FEATURES, PRESETS, load_artifacts, validate_input, predict_records
from study_validation import load_verified_study, verify_prediction_table
sys.path.insert(0, str(RUNTIME / 'App'))
from workbench import parse_csv


class UpgradeContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.binary, cls.multi, cls.meta = load_artifacts()
        cls.raw, cls.X, cls.y, cls.ym, cls.splits = load_verified_study(cls.meta)

    def setUp(self):
        self.frame = pd.DataFrame([PRESETS['Hồ sơ A']])

    def test_huge_finite_value_rejected_before_inference(self):
        frame = self.frame.assign(AST=1e308)
        with self.assertRaisesRegex(ValueError, 'float32'):
            validate_input(frame)

    def test_complex_values_are_not_silently_truncated(self):
        with warnings.catch_warnings(record=True) as caught:
            with self.assertRaisesRegex(ValueError, 'số thực'):
                validate_input(self.frame.assign(AST=20 + 7j))
        self.assertEqual(len(caught), 0)

    def test_boolean_is_not_a_measurement_or_sex_code(self):
        for feature in ['Age', 'Sex', 'AST']:
            with self.subTest(feature=feature), self.assertRaisesRegex(ValueError, feature):
                validate_input(self.frame.assign(**{feature: True}))

    def test_nullable_lab_values_remain_missing(self):
        self.frame['ALT'] = pd.Series([pd.NA], dtype='Float64')
        validated = validate_input(self.frame)
        self.assertTrue(pd.isna(validated.ALT.iloc[0]))
        result = predict_records(validated, self.binary, self.multi)
        self.assertTrue(np.isfinite(result['binary_probability']).all())

    def test_large_outside_observed_value_is_still_allowed(self):
        result = predict_records(self.frame.assign(AST=10000), self.binary, self.multi)
        self.assertTrue(np.isfinite(result['multiclass_probability']).all())

    def test_nul_in_csv_is_rejected_without_truncating_cell(self):
        csv = self.frame.to_csv(index=False).replace('35,', '35\x00hidden,', 1).encode()
        with self.assertRaisesRegex(ValueError, 'NUL'):
            parse_csv(csv)

    def test_probability_nan_is_rejected(self):
        fake = {'pipeline': SimpleNamespace(predict=lambda X: np.zeros(len(X), dtype=int),
                                            predict_proba=lambda X: np.full((len(X), 2), np.nan))}
        with self.assertRaisesRegex(ValueError, 'xác suất'):
            predict_records(self.frame, fake, self.multi)

    def test_dataset_checksum_mismatch_stops_analysis(self):
        metadata = copy.deepcopy(self.meta)
        metadata['dataset_sha256'] = '0' * 64
        with self.assertRaisesRegex(ValueError, 'Dataset checksum'):
            load_verified_study(metadata)

    def test_split_must_match_declared_seed(self):
        metadata = copy.deepcopy(self.meta)
        metadata['seed'] += 1
        with self.assertRaisesRegex(ValueError, 'declared stratified split'):
            load_verified_study(metadata)

    def test_duplicate_and_fractional_split_indices_rejected(self):
        for mode in ['duplicate', 'fractional', 'bool']:
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as temp:
                directory = Path(temp)
                (directory / 'Data').mkdir()
                (directory / 'Results').mkdir()
                shutil.copy2(RUNTIME / 'Data/HepatitisCdata.csv', directory / 'Data/HepatitisCdata.csv')
                splits = copy.deepcopy(self.splits)
                splits['binary_test'][0] = {'duplicate': splits['binary_test'][1],
                                             'fractional': 12.5, 'bool': True}[mode]
                (directory / 'Results/split_indices.json').write_text(json.dumps(splits), encoding='utf-8')
                with self.assertRaisesRegex(ValueError, 'indices|checksum'):
                    load_verified_study(self.meta, directory)

    def test_prediction_rows_cannot_be_substituted_or_duplicated(self):
        table = pd.read_csv(RUNTIME / 'Results/binary_test_predictions.csv')
        table.loc[0, 'source_index'] = table.loc[1, 'source_index']
        with self.assertRaisesRegex(ValueError, 'entire saved test partition'):
            verify_prediction_table('binary', table, self.X, self.y,
                                    self.splits['binary_test'], self.binary['pipeline'])

    def test_fractional_prediction_indices_cannot_be_truncated(self):
        table = pd.read_csv(RUNTIME / 'Results/binary_test_predictions.csv')
        table['source_index'] = table.source_index.astype(float) + .25
        with self.assertRaisesRegex(ValueError, 'integer'):
            verify_prediction_table('binary', table, self.X, self.y,
                                    self.splits['binary_test'], self.binary['pipeline'])

    def test_saved_probabilities_are_verified(self):
        table = pd.read_csv(RUNTIME / 'Results/binary_test_predictions.csv')
        table.loc[0, 'probability_class1'] = .123456
        with self.assertRaisesRegex(ValueError, 'probabilities'):
            verify_prediction_table('binary', table, self.X, self.y,
                                    self.splits['binary_test'], self.binary['pipeline'])

    def test_training_failure_does_not_publish_partial_outputs(self):
        import train_models
        with tempfile.TemporaryDirectory() as temp:
            destination = Path(temp) / 'outputs'
            with mock.patch.object(train_models, 'train_study', side_effect=RuntimeError('simulated fit failure')):
                with self.assertRaisesRegex(RuntimeError, 'simulated fit failure'):
                    train_models.main(['--output-dir', str(destination)])
            self.assertFalse((destination / 'Models').exists())
            self.assertFalse((destination / 'Results').exists())
            self.assertEqual(list(destination.iterdir()), [])

    def test_publish_removes_obsolete_v3_outputs_only(self):
        from train_models import publish_study, OBSOLETE_RESULTS
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            staging, destination = root / 'staging', root / 'destination'
            for folder in [staging / 'Models', destination / 'Results', destination / 'Figures']:
                folder.mkdir(parents=True)
            (staging / 'Models/model_metadata.json').write_text(json.dumps({'best_binary_model': 'Support Vector Machine'}))
            self.assertIn('binary_Support_Vector_Machine_grid.csv', OBSOLETE_RESULTS)
            for name in ['nested_binary_predictions.csv', 'binary_Support_Vector_Machine_grid.csv', 'keep.txt']:
                (destination / 'Results' / name).write_text('old')
            (destination / 'Figures/selected_tree.png').write_bytes(b'old tree')
            publish_study(staging, destination)
            self.assertFalse((destination / 'Results/nested_binary_predictions.csv').exists())
            self.assertFalse((destination / 'Results/binary_Support_Vector_Machine_grid.csv').exists())
            self.assertFalse((destination / 'Figures/selected_tree.png').exists())
            self.assertEqual((destination / 'Results/keep.txt').read_text(), 'old')
            self.assertTrue((destination / 'Models/model_metadata.json').exists())

    def test_binary_label_equals_calibrated_probability_at_threshold(self):
        from project_core import classifier_parts
        parts = classifier_parts(self.binary['pipeline'])
        self.assertEqual(parts['threshold'], self.meta['decision_threshold'])
        self.assertEqual(type(parts['calibrated']).__name__, 'CalibratedClassifierCV')
        probability = self.binary['pipeline'].predict_proba(self.X)[:, 1]
        np.testing.assert_array_equal(self.binary['pipeline'].predict(self.X),
                                      (probability >= parts['threshold']).astype(int))

    def test_threshold_tampering_is_rejected(self):
        metadata = copy.deepcopy(self.meta)
        metadata['decision_threshold'] = .5
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            for name in ['best_model_binary.pkl', 'best_model_multiclass.pkl']:
                shutil.copy2(RUNTIME / 'Models' / name, folder / name)
            (folder / 'model_metadata.json').write_text(json.dumps(metadata), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'threshold'):
                load_artifacts(folder)

    def test_model_comparison_matches_saved_selection(self):
        from model_comparison import fold_scores, compare
        for task, key in [('binary', 'best_binary_model'), ('multi', 'best_multiclass_model')]:
            summary = compare(fold_scores(task))   # fold_scores also asserts fold means == saved CV means
            self.assertEqual(summary['selected'], self.meta[key])
            self.assertTrue(all(0 <= r['p_naive'] <= r['p_corrected'] <= 1 for r in summary['rows'] if 'gap' in r))

    def test_corrected_ttest_hand_example(self):
        from model_comparison import corrected_paired_ttest
        # d = [.1,.2,.3,.4,.5]: mean .3, sample var .025; corrected se = sqrt((1/5+1/4)*.025) = .10607
        gap, p_naive, p_corr = corrected_paired_ttest([.1, .2, .3, .4, .5], [0] * 5, 1 / 4)
        from scipy import stats
        self.assertAlmostEqual(gap, .3)
        self.assertAlmostEqual(p_corr, 2 * stats.t.sf(.3 / np.sqrt(.45 * .025), 4))
        self.assertLess(p_naive, p_corr)


if __name__ == '__main__':
    unittest.main(verbosity=2)
