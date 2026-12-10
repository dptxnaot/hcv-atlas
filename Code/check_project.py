"""One command for environment diagnosis and isolated project acceptance.

Default: verify environment, source syntax, models, splits and saved predictions.
--full: additionally run regression/UI tests, diagnostics, learning examples,
figures and notebook Run All in a temporary copy. Never retrains saved models.
Every run also compares all code with Code/code_lock.json (the single agreed team version).
--update-lock: team lead only, after the team agrees on a change.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import ast
import hashlib
import importlib.metadata
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
LOCK_PATH = ROOT / 'Code/code_lock.json'
NOTEBOOK = 'Code/01_Do_an_Hoc_May_DA06_Hepatitis_C.ipynb'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def notebook_source_sha(path):
    # Only cell types and sources are locked; outputs change on every Run All.
    book = json.loads(path.read_text(encoding='utf-8'))
    cells = [[c['cell_type'], ''.join(c['source']).replace('\r\n', '\n')] for c in book['cells']]
    return hashlib.sha256(json.dumps(cells, ensure_ascii=False).encode('utf-8')).hexdigest()


def code_fingerprint():
    patterns = ['Code/*.py', 'App/*.py', 'App/*.css', 'Code/requirements.txt', '.streamlit/config.toml', '*.bat']
    files = sorted({p for pattern in patterns for p in ROOT.glob(pattern) if p.is_file()})
    # Line endings are normalised so a Git or editor CRLF conversion is not reported as an edit.
    fingerprint = {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes().replace(b'\r\n', b'\n')).hexdigest()
                   for p in files}
    fingerprint[NOTEBOOK + ' (source cells)'] = notebook_source_sha(ROOT / NOTEBOOK)
    return fingerprint


def compare_with_lock():
    if not LOCK_PATH.is_file():
        raise FileNotFoundError('Missing Code/code_lock.json; the agreed code version has not been locked')
    locked = json.loads(LOCK_PATH.read_text(encoding='utf-8'))['files']
    current = code_fingerprint()
    changed = sorted(n for n in locked.keys() & current.keys() if locked[n] != current[n])
    added, removed = sorted(current.keys() - locked.keys()), sorted(locked.keys() - current.keys())
    if changed or added or removed:
        raise RuntimeError('Code differs from the locked team version. Changed: ' + ', '.join(changed or ['-'])
                           + ' | New: ' + ', '.join(added or ['-']) + ' | Missing: ' + ', '.join(removed or ['-'])
                           + '. Restore the shared copy, or agree the change with the team lead who re-locks it.')
    return {'locked_files': len(locked)}


def update_lock():
    data = {'purpose': 'Phiên bản code chung đã thống nhất của DA06. Không ai sửa riêng; mọi thay đổi do trưởng nhóm '
                       'thực hiện sau khi cả nhóm đồng ý, rồi chạy check_project.py --full và khóa lại.',
            'locked_at_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
            'files': code_fingerprint()}
    LOCK_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return data


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full', action='store_true', help='Run acceptance in an isolated temporary copy, including notebook Run All')
    parser.add_argument('--output', type=Path, help='JSON log; default Results/acceptance_check.json')
    parser.add_argument('--update-lock', action='store_true',
                        help='Team lead only: record the current agreed code in Code/code_lock.json, then exit')
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    if args.update_lock:
        data = update_lock()
        print(f"Locked {len(data['files'])} code files in {LOCK_PATH}. Run check_project.py --full next.")
        return 0
    started = time.perf_counter()
    checks = []
    report = {'started_at_utc': datetime.now(timezone.utc).isoformat(), 'python': sys.version,
              'python_executable': sys.executable, 'technical_folder': str(ROOT),
              'full_acceptance_requested': args.full, 'checks': checks,
              'model_retraining': False, 'second_machine_test': False,
              'browser_note': 'AppTest runs Streamlit logic; it does not replace a real-browser or projector review.'}
    protected_paths = [ROOT / 'Data/HepatitisCdata.csv', *sorted((ROOT / 'Models').glob('*'))]
    before = {p.relative_to(ROOT).as_posix(): sha(p) for p in protected_paths if p.is_file()}
    source_paths = [p for directory in ['Code', 'App'] for p in sorted((ROOT / directory).glob('*.py'))]
    source_before = {p.relative_to(ROOT).as_posix(): sha(p) for p in source_paths}

    def check(name, owner, operation):
        print('RUN ', name, flush=True)
        began = time.perf_counter()
        entry = {'name': name, 'owner': owner}
        try:
            entry['details'] = operation()
            entry['status'] = 'PASS'
        except Exception as exc:
            entry.update(status='FAIL', error=f'{type(exc).__name__}: {exc}', traceback=traceback.format_exc())
        entry['elapsed_seconds'] = time.perf_counter() - began
        checks.append(entry)
        print(entry['status'], name, entry.get('error', ''), flush=True)
        return entry['status'] == 'PASS'

    def environment():
        if sys.version_info[:2] != (3, 12):
            raise RuntimeError('Select Python 3.12 for both the editor and notebook kernel, then run this command again.')
        versions, problems = {}, []
        for line in (ROOT / 'Code/requirements.txt').read_text(encoding='utf-8').splitlines():
            if not line.strip() or line.startswith('#'):
                continue
            name, expected = line.split('==')
            try:
                installed = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                installed = None
            versions[name] = {'expected': expected, 'installed': installed}
            if installed != expected:
                problems.append(f'{name}: expected {expected}, installed {installed}')
        report['packages'] = versions
        if problems:
            command = f'"{sys.executable}" -m pip install -r "{ROOT / "Code/requirements.txt"}"'
            raise RuntimeError('; '.join(problems) + '\nInstall into the selected Python with: ' + command)
        return versions

    ready = check('Python and pinned dependencies', 'Toàn', environment)

    def syntax():
        names = []
        for directory in ['Code', 'App']:
            for path in sorted((ROOT / directory).glob('*.py')):
                ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
                names.append(path.relative_to(ROOT).as_posix())
        return names

    check('All Python sources parse', 'Cả nhóm', syntax)
    check('Code matches the locked team version (code_lock.json)', 'Toàn', compare_with_lock)
    if ready:
        def study():
            from project_core import load_artifacts
            from study_validation import load_verified_study, verify_prediction_table
            import pandas as pd
            binary, multi, metadata = load_artifacts()
            raw, X, y, ym, splits = load_verified_study(metadata)
            for task, artifact, target in [('binary', binary, y), ('multiclass', multi, ym)]:
                frame = pd.read_csv(ROOT / f'Results/{task}_test_predictions.csv')
                verify_prediction_table(task, frame, X, target, splits[task + '_test'], artifact['pipeline'])
            report['run_id'] = metadata['run_id']
            return {'observations': len(raw), 'features': list(X.columns), 'run_id': metadata['run_id'],
                    'models': metadata['artifact_sha256'], 'saved_prediction_tables': 'verified against the loaded models'}
        ready = check('Dataset, models, declared splits and prediction tables', 'Hưng, Châu, Quang', study)

    if args.full and ready:
        with tempfile.TemporaryDirectory(prefix='DA06_acceptance_') as temporary:
            isolated = Path(temporary) / 'Ky_thuat'
            shutil.copytree(ROOT, isolated, ignore=shutil.ignore_patterns('__pycache__', '.da06_training_*', '.venv'))
            report['isolated_copy_used'] = True
            scripts = ['test_upgrade_contracts.py', 'test_load_model.py', 'test_app_workbench.py',
                       'analyze_errors.py', 'algorithm_walkthrough.py', 'model_comparison.py',
                       'build_presentation_figures.py']
            script_checks = []
            for script in scripts:
                def execute(script=script):
                    run = subprocess.run([sys.executable, '-B', '-X', 'utf8', str(isolated / 'Code' / script)],
                                         cwd=isolated, capture_output=True, text=True, encoding='utf-8', timeout=240)
                    details = {'returncode': run.returncode, 'stdout': run.stdout, 'stderr': run.stderr}
                    if run.returncode:
                        raise RuntimeError(f'{script} exited {run.returncode}\n{run.stdout[-3000:]}\n{run.stderr[-5000:]}')
                    if script == 'test_upgrade_contracts.py':
                        details['test_count'] = int(re.search(r'Ran (\d+) tests', run.stderr).group(1))
                    elif script in ['test_load_model.py', 'test_app_workbench.py']:
                        log = 'test_results.json' if script == 'test_load_model.py' else 'app_upgrade_tests.json'
                        result = json.loads((isolated / 'Results' / log).read_text(encoding='utf-8'))
                        details['test_count'] = len(result['checks'])
                    return details
                success = check(script, 'Chủ sở hữu module', execute)
                script_checks.append(checks[-1])
                if not success:
                    break
            if all(c['status'] == 'PASS' for c in script_checks) and len(script_checks) == len(scripts):
                def notebook():
                    import nbformat
                    from jupyter_client import AsyncKernelManager
                    from jupyter_client.kernelspec import KernelSpecManager
                    from nbclient import NotebookClient
                    path = isolated / 'Code/01_Do_an_Hoc_May_DA06_Hepatitis_C.ipynb'
                    book = nbformat.read(path, as_version=4)
                    if not any('RUN_TRAINING = False' in cell.source for cell in book.cells if cell.cell_type == 'code'):
                        raise ValueError('Notebook must keep RUN_TRAINING=False for acceptance without retraining')
                    kernels = Path(temporary) / 'kernels'
                    spec = kernels / 'da06-verified'
                    spec.mkdir(parents=True)
                    (spec / 'kernel.json').write_text(json.dumps({
                        'argv': [sys.executable, '-m', 'ipykernel_launcher', '-f', '{connection_file}'],
                        'display_name': 'Python 3.12 DA06 verified',
                        'language': 'python',
                    }), encoding='utf-8')
                    manager = KernelSpecManager(kernel_dirs=[str(kernels)], ensure_native_kernel=False)
                    kernel = AsyncKernelManager(kernel_name=spec.name, kernel_spec_manager=manager)
                    NotebookClient(book, km=kernel, timeout=180,
                                   resources={'metadata': {'path': str(isolated)}}).execute(cleanup_kc=True)
                    code_cells = [c for c in book.cells if c.cell_type == 'code']
                    if any(o.output_type == 'error' for c in code_cells for o in c.outputs):
                        raise RuntimeError('Notebook contains an error output')
                    return {'cells': len(book.cells), 'code_cells': len(code_cells), 'errors': 0,
                            'RUN_TRAINING': False, 'cwd': str(isolated), 'kernel_python': sys.executable}
                check('Notebook Restart and Run All', 'Cả nhóm', notebook)
            report['software_checks_passed'] = sum(c.get('details', {}).get('test_count', 0)
                                                   for c in script_checks if c['status'] == 'PASS')
        report['temporary_copy_removed'] = True

    after = {name: sha(ROOT / name) for name in before}
    report['protected_sha256_before'] = before
    report['protected_sha256_after'] = after
    if before != after:
        checks.append({'name': 'Original dataset and saved models unchanged', 'status': 'FAIL', 'owner': 'Toàn'})
    source_after = {p.relative_to(ROOT).as_posix(): sha(p) for p in source_paths}
    report['source_sha256'] = source_before
    report['source_sha256_after'] = source_after
    if source_before != source_after:
        checks.append({'name': 'Code stayed unchanged during acceptance', 'status': 'FAIL', 'owner': 'Cả nhóm',
                       'error': 'Code changed during this run; rerun acceptance for the final source version.'})
    report['status'] = 'PASS' if checks and all(c['status'] == 'PASS' for c in checks) else 'FAIL'
    report['elapsed_seconds'] = time.perf_counter() - started
    report['finished_at_utc'] = datetime.now(timezone.utc).isoformat()
    destination = args.output or ROOT / 'Results/acceptance_check.json'
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(report['status'], 'Log:', destination, flush=True)
    return 0 if report['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
