"""HCV Atlas: Streamlit app that predicts with the saved DA06 pipelines and never refits them."""
from pathlib import Path
import base64
import hashlib
import html
import json
import os
import sys
from importlib.util import find_spec

# A different interpreter (e.g. the Microsoft Store Python picked by VS Code) may lack the libraries.
# Say which Python is running and how to fix it, instead of a bare ModuleNotFoundError.
_MISSING = [name for name in ('streamlit', 'altair', 'numpy', 'pandas', 'sklearn', 'joblib') if find_spec(name) is None]
if _MISSING:
    raise SystemExit(
        f'Python đang chạy app: {sys.executable}\n'
        f'Python này chưa cài: {", ".join(_MISSING)}.\n'
        'Cách sửa: bấm đúp 00_Cai_Dat_Moi_Truong.bat trong thư mục Ky_thuat, rồi trong VS Code chọn '
        'Python: Select Interpreter -> C:\\Users\\Public\\DA06_venv\\Scripts\\python.exe.\n'
        f'Hoặc cài vào chính Python này: "{sys.executable}" -m pip install -r Code/requirements.txt')
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
for folder in [APP_DIR.parent / 'Code', APP_DIR]:
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))
from project_core import RUNTIME, FEATURES, CATEGORY_MAP, CLASS_NAMES, PRESETS, load_artifacts, load_dataset, classifier_parts
from workbench import (APP_VERSION, DISCLAIMER, make_snapshot, snapshot_json,
                       MAX_ROWS, parse_upload, prediction_table, source_fingerprint)

# VS Code's Run Python File invokes `python app.py`. Start a real Streamlit
# session in that case; a bare execution otherwise only logs context warnings.
if __name__ == '__main__':
    from streamlit.runtime.scriptrunner_utils.script_run_context import get_script_run_ctx
    if get_script_run_ctx(suppress_warning=True) is None:
        from streamlit.web import cli as streamlit_cli
        os.chdir(APP_DIR.parent)
        sys.argv = ['streamlit', 'run', str(APP_DIR / 'app.py'), *sys.argv[1:]]
        raise SystemExit(streamlit_cli.main())

st.set_page_config(page_title='HCV Atlas · Nhóm 03', page_icon=str(APP_DIR / 'assets' / 'liver' / 'icon.png'), layout='wide',
                   initial_sidebar_state='collapsed')
st.html('<style>' + (APP_DIR / 'styles.css').read_text(encoding='utf-8') + '</style>')

LABS = FEATURES[2:]
LAB_VN = {'ALB': 'Albumin', 'ALP': 'Phosphatase kiềm', 'ALT': 'Men gan ALT', 'AST': 'Men gan AST',
          'BIL': 'Bilirubin', 'CHE': 'Cholinesterase', 'CHOL': 'Cholesterol', 'CREA': 'Creatinine',
          'GGT': 'Gamma-GT', 'PROT': 'Protein toàn phần'}
# Five dataset labels, ordered from healthy donor to cirrhosis. Colour encodes that order.
LAB_UNIT = {'ALB': 'g/L', 'ALP': 'U/L', 'ALT': 'U/L', 'AST': 'U/L', 'BIL': 'µmol/L', 'CHE': 'kU/L',
            'CHOL': 'mmol/L', 'CREA': 'µmol/L', 'GGT': 'U/L', 'PROT': 'g/L'}   # đơn vị theo Bảng 3.1 của báo cáo
CLASS_VN = ['Người hiến máu khỏe', 'Hiến máu – nghi ngờ', 'Viêm gan (Hepatitis)', 'Xơ hóa gan (Fibrosis)', 'Xơ gan (Cirrhosis)']
CLASS_SHORT = ['Khỏe', 'Nghi ngờ', 'Viêm gan', 'Xơ hóa', 'Xơ gan']
CLASS_COLOR = ['#15803D', '#B45309', '#C2410C', '#B91C1C', '#881337']
CLASS_BG = ['#DCFCE7', '#FEF3C7', '#FFEDD5', '#FEE2E2', '#FFE4E6']
NORMAL = ('#15803D', '#DCFCE7')
ORIGINAL_LABEL = {code: label for label, code in CATEGORY_MAP.items()}   # nhãn gốc trong cột Category
# Hình minh họa nhóm nhãn (TV3 cung cấp, nguồn ghi trong App/assets/liver/NGUON_ANH.txt). Nhóm nghi ngờ dùng hình gan khỏe.
LIVER_ART = ['healthy.png', 'healthy.png', 'hepatitis.png', 'fibrosis.png', 'cirrhosis.png']
ATTENTION = ('#C2410C', '#FFEDD5')


def vn(value, digits=1, percent=False):
    """Vietnamese number format: decimal comma."""
    text = f'{value * 100:.{digits}f}%' if percent else f'{value:.{digits}f}'
    return text.replace('.', ',')


def liver_img(code, cls='liver'):
    path = APP_DIR / 'assets' / 'liver' / LIVER_ART[code]
    if not path.exists():
        return ''
    data = base64.b64encode(path.read_bytes()).decode('ascii')
    return f'<img class="{cls}" src="data:image/png;base64,{data}" alt="Hình minh họa nhóm {html.escape(CLASS_VN[code])}">'


@st.cache_data
def liver_thumbs():
    from io import BytesIO
    from PIL import Image
    out = {}
    for code, name in enumerate(LIVER_ART):
        im = Image.open(APP_DIR / 'assets' / 'liver' / name).convert('RGBA')
        im.thumbnail((72, 52))
        buf = BytesIO(); im.save(buf, format='PNG')
        out[code] = 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode('ascii')
    return out


def lab_number(value):
    return f'{value:.2f}'.rstrip('0').rstrip('.').replace('.', ',')


def section(title, description=''):
    st.markdown(f'### {title}')
    if description:
        st.caption(description)


def pipeline_description(artifact):
    """Describe the fitted steps rather than assuming a particular winning family."""
    names = []
    for name, step in artifact['pipeline'].steps:
        if isinstance(step, str) and step == 'passthrough':
            continue
        if name == 'imputer' and getattr(step, 'strategy', None) == 'median':
            names.append('Điền trung vị')
        elif name == 'scaler':
            power = any(type(t).__name__ == 'PowerTransformer' for _, t, _ in getattr(step, 'transformers', []))
            names.append('Yeo-Johnson + chuẩn hóa' if power else 'Chuẩn hóa')
        else:
            parts = classifier_parts(artifact['pipeline'])
            base = parts['base']
            label = type(base).__name__
            if label == 'SVC':
                label += ' ' + base.kernel.upper()
            names.append(label)
            if parts['calibrated'] is not None:
                names.append('hiệu chuẩn sigmoid')
            if parts['threshold'] is not None:
                names.append(f'ngưỡng {vn(parts["threshold"], 1, True)}')
    return ' → '.join(names)


def gauge(probability, color):
    # st.html sanitises SVG away, so the ring is a CSS conic-gradient.
    return (f'<div class="ring" role="img" aria-label="Xác suất cần chú ý {vn(probability, percent=True)}" '
            f'style="background:conic-gradient({color} {probability * 100:.2f}%, #FFFFFFCC 0)">'
            f'<div><b style="color:{color}">{vn(probability, percent=True)}</b><small>cần chú ý</small></div></div>')


def stat_card(label, value, note, color='#0F766E'):
    return (f'<div class="stat" style="--c:{color}"><div class="stat-label">{html.escape(label)}</div>'
            f'<div class="stat-value">{html.escape(value)}</div><div class="stat-note">{html.escape(note)}</div></div>')


def lab_tile(feature, value, reference):
    q1, median, q3 = reference.loc[feature, [.25, .5, .75]]
    if value is None:
        color, background, tag, shown, mark = '#64748B', '#F1F5F9', 'Thiếu · điền trung vị', '—', ''
    else:
        ratio = value / median if median else float('nan')
        if value > q3:
            color, background, tag = '#B91C1C', '#FEE2E2', f'↑ Cao · ×{vn(ratio)}'
        elif value < q1:
            color, background, tag = '#1D4ED8', '#DBEAFE', f'↓ Thấp · ×{vn(ratio)}'
        else:
            color, background, tag = '#15803D', '#DCFCE7', '✓ Khoảng phổ biến'
        position = 30 + 40 * (value - q1) / (q3 - q1) if q3 > q1 else 50
        shown = lab_number(value)
        mark = f'<span class="mark" style="left:{min(max(position, 3), 97):.1f}%"></span>'
    return (f'<div class="lab" style="--c:{color};--bg:{background}">'
            f'<div class="lab-name"><b>{feature}</b><span>{html.escape(LAB_VN[feature])} · {LAB_UNIT[feature]}</span></div>'
            f'<div class="lab-value">{shown}</div><span class="lab-tag">{html.escape(tag)}</span>'
            f'<div class="lab-bar"><span class="band"></span>{mark}</div>'
            f'<div class="lab-foot">Trung vị người khỏe: {lab_number(median)} {LAB_UNIT[feature]}</div></div>')


def row_keys(frame):
    return [tuple(None if pd.isna(v) else round(float(v), 6) for v in row)
            for row in frame[FEATURES].itertuples(index=False)]


@st.cache_data
def training_rows(expected_hash, csv_fingerprint):
    """Feature rows used to fit either saved model; only for the overlap notice on uploaded files."""
    get_dataset(expected_hash, csv_fingerprint)
    features = load_dataset()[1]
    split = json.loads((RUNTIME / 'Results/split_indices.json').read_text(encoding='utf-8'))
    used = sorted(set(split['binary_train']) | set(split['multiclass_train']))
    return set(row_keys(features.iloc[used]))


@st.cache_resource
def get_models(directory, file_fingerprint):
    return load_artifacts(directory)


@st.cache_data
def get_dataset(expected_hash, csv_fingerprint):
    path = RUNTIME / 'Data/HepatitisCdata.csv'
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected_hash:
        raise ValueError('CSV không khớp bộ mô hình. Cần kiểm tra lại dữ liệu nguồn.')
    return load_dataset()[0]


@st.cache_data
def donor_reference(expected_hash, csv_fingerprint):
    """Quartiles of the 533 blood donors: a descriptive reference, not a clinical range."""
    raw = get_dataset(expected_hash, csv_fingerprint)
    return raw.loc[raw.Category == '0=Blood Donor', LABS].quantile([.25, .5, .75]).T


try:
    directory = Path(os.environ.get('DA06_MODELS_DIR', str(RUNTIME / 'Models')))
    # Content hashes also invalidate a warm cache when files are replaced with
    # the same byte length and preserved modification time.
    fingerprint = tuple((name, hashlib.sha256((directory/name).read_bytes()).hexdigest())
                        for name in ['model_metadata.json', 'best_model_binary.pkl', 'best_model_multiclass.pkl'])
    binary, multi, meta = get_models(str(directory), fingerprint)
except Exception as exc:
    st.error(f'Không nạp được bộ mô hình đồng bộ: {exc}')
    st.stop()
if meta.get('runtime_version_warnings'):
    st.warning('Phiên bản thư viện khác lúc huấn luyện: ' + '; '.join(meta['runtime_version_warnings'])
               + '. Mô hình vẫn nạp được, nhưng nên cài đúng requirements.txt.')

csv_path = RUNTIME / 'Data/HepatitisCdata.csv'
try:
    csv_hash = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    raw = get_dataset(meta['dataset_sha256'], csv_hash)
    reference = donor_reference(meta['dataset_sha256'], csv_hash)
    data_error = None
except (OSError, ValueError) as exc:
    raw, reference, data_error = None, None, str(exc)

def quick_predict(name):
    # callback: chạy trước lần vẽ lại, nên được phép đặt giá trị cho ô chọn hồ sơ
    st.session_state['preset'] = name
    st.session_state['last_prediction'] = make_snapshot(dict(PRESETS[name]), binary, multi, meta, name)


def report_html(result):
    """Phiếu kết quả in được: một tệp HTML tự chứa (CSS và hình nhúng sẵn)."""
    k, attention = result['multiclass'], result['binary'] == 1
    c_bin = ATTENTION[0] if attention else NORMAL[0]
    rows = ''
    for f in ['Age', 'Sex'] + LABS:
        v = result['input'][f]
        if f == 'Age':
            name, shown, note = 'Tuổi (năm)', str(int(v)), ''
        elif f == 'Sex':
            name, shown, note = 'Giới tính', 'Nam' if v == 1 else 'Nữ', ''
        else:
            name = f'{f} · {LAB_VN[f]} ({LAB_UNIT[f]})'
            shown = 'Thiếu (điền trung vị)' if v is None else lab_number(v)
            q1, med, q3 = reference.loc[f, [.25, .5, .75]] if reference is not None else (None, None, None)
            note = '' if v is None or med is None else ('↑ Cao' if v > q3 else '↓ Thấp' if v < q1 else '✓ Phổ biến') + f' · trung vị người khỏe {lab_number(med)}'
        rows += f'<tr><td>{html.escape(name)}</td><td><b>{html.escape(shown)}</b></td><td>{html.escape(note)}</td></tr>'
    probs = ''.join(f'<div class="p"><span>{html.escape(CLASS_VN[i])}</span><i><em style="width:{p*100:.1f}%;background:{CLASS_COLOR[i]}"></em></i><b>{vn(p, percent=True)}</b></div>'
                    for i, p in enumerate(result['multiclass_probability']))
    warn = '<div class="warn">Hai mô hình không thống nhất: nên xem như hồ sơ cần kiểm tra thêm.</div>' if result['disagreement'] else ''
    return f'''<!DOCTYPE html><html lang="vi"><head><meta charset="utf-8"><title>Phiếu kết quả HCV Atlas · {html.escape(result["profile"])}</title>
<style>body{{font-family:'Segoe UI',Arial,sans-serif;color:#10302C;max-width:820px;margin:28px auto;padding:0 24px}}
header{{display:flex;justify-content:space-between;align-items:center;border-bottom:3px solid #0F766E;padding-bottom:10px}}
h1{{font-size:22px;margin:0}} small{{color:#55706A}} h2{{font-size:16px;margin:22px 0 8px;color:#0F766E}}
.grid{{display:grid;grid-template-columns:1fr 1fr;gap:14px}} .card{{border:1px solid #DCE7E3;border-radius:12px;padding:14px 16px}}
.big{{font-size:24px;font-weight:800}} .card img{{float:right;width:120px}}
table{{width:100%;border-collapse:collapse;font-size:13px}} td{{padding:6px 8px;border-bottom:1px solid #E9F0EE}}
.p{{display:grid;grid-template-columns:200px 1fr 60px;gap:10px;align-items:center;font-size:13px;margin:4px 0}}
.p i{{height:8px;background:#E6EEEB;border-radius:6px;overflow:hidden;display:block}} .p em{{display:block;height:100%}} .p b{{text-align:right}}
.warn{{background:#FEF9C3;border-radius:10px;padding:10px 12px;margin-top:12px;font-size:13px}}
footer{{margin-top:24px;font-size:11px;color:#6A817C;border-top:1px solid #DCE7E3;padding-top:8px}}
@media print{{body{{margin:0}}}}</style></head><body>
<header><div><h1>Phiếu kết quả · HCV Atlas</h1><small>Đồ án Học máy DA06 · Nhóm 03 · HUIT</small></div><small>{html.escape(result["profile"])}</small></header>
{warn}<h2>Nhận định của hai mô hình</h2><div class="grid">
<div class="card"><small>NHỊ PHÂN · {html.escape(binary_title)}</small><div class="big" style="color:{c_bin}">{"Cần chú ý" if attention else "Bình thường"}</div>
<small>Xác suất cần chú ý {vn(result["probability"][1], percent=True)}</small></div>
<div class="card">{liver_img(k)}<small>5 NHÓM · {html.escape(multi_title)}</small><div class="big" style="color:{CLASS_COLOR[k]}">{html.escape(CLASS_VN[k])}</div>
<small>Nhãn gốc: {html.escape(ORIGINAL_LABEL[k])}</small></div></div>
<h2>Xác suất từng nhóm (Random Forest)</h2>{probs}
<h2>Hồ sơ đầu vào</h2><table>{rows}</table>
<footer>Ứng dụng phục vụ học tập, không dùng để chẩn đoán. Hình gan chỉ minh họa nhóm nhãn của bộ dữ liệu. Mã lần chạy mô hình: {html.escape(result["run_id"])}</footer>
</body></html>'''


previous = st.session_state.get('last_prediction', {})
if previous and (previous.get('run_id') != meta['run_id'] or previous.get('artifact_sha256') != meta['artifact_sha256']):
    st.session_state.pop('last_prediction', None)

binary_title = {'Support Vector Machine': 'SVM'}.get(meta['best_binary_model'], meta['best_binary_model'])
multi_title = meta['best_multiclass_model']

with st.sidebar:
    st.html('<div class="brand"><div class="brand-mark">H</div><div><div class="brand-name">HCV<span>Atlas</span></div>'
            '<div class="brand-sub">Đồ án Học máy · Nhóm 03 · HUIT</div></div></div>'
            '<div class="side-status"><span class="dot"></span><div>Mô hình đã sẵn sàng'
            '<small>Đã kiểm tra mã băm khi nạp</small></div></div>'
            f'<div class="side-model"><small>Nhị phân · khỏe hay cần chú ý</small><b>{html.escape(meta["best_binary_model"])}</b></div>'
            f'<div class="side-model"><small>Đa lớp · 5 nhóm</small><b>{html.escape(multi_title)}</b></div>')
    st.caption('Ứng dụng chỉ nạp mô hình đã lưu để dự đoán, không huấn luyện lại.')
    with st.expander('Thông tin phiên bản'):
        st.caption(f'Giao diện {APP_VERSION}')
        st.caption(meta['run_id'])
        st.json({'models': meta['artifact_sha256'], 'dataset': meta['dataset_sha256']}, expanded=False)

st.html('<div class="hero">' + liver_img(0, 'hero-art') + '<div class="hero-eyebrow">HCV Atlas · Đồ án Học máy · DA06 · Nhóm 03</div><h1>Sàng lọc viêm gan C từ 12 chỉ số xét nghiệm máu</h1>'
        '<p>Nhập hồ sơ hoặc tải file CSV. Hai mô hình học máy cho biết hồ sơ giống người hiến máu khỏe '
        'hay cần chú ý, và gần với nhóm bệnh nào nhất.</p>'
        '<div class="chips"><span>615 người trong dữ liệu</span><span>12 đặc trưng</span>'
        f'<span>{html.escape(binary_title)} · nhị phân</span><span>{html.escape(multi_title)} · 5 nhóm</span></div>'
        f'<div class="hero-note">{html.escape(DISCLAIMER)}</div></div>')

predict_tab, batch_tab, model_tab = st.tabs(
    [':material/stethoscope: Dự đoán một hồ sơ', ':material/upload_file: Xử lý file CSV',
     ':material/insights: Mô hình & dữ liệu'])

with predict_tab:
    left, right = st.columns([1, 1.12], gap='large')
    with left:
        with st.container(border=True, key='input_panel'):
            section('Hồ sơ đầu vào', 'Chọn hồ sơ mẫu hoặc tự nhập, rồi bấm Dự đoán.')
            preset = st.selectbox('Hồ sơ mẫu', ['Tự nhập', *PRESETS.keys()], key='preset',
                                  help='A, B, C là dữ liệu giả lập để thử ứng dụng, không phải bệnh nhân thật.')
            defaults = PRESETS.get(preset, PRESETS['Hồ sơ A'])
            missing = st.multiselect('Chỉ số chưa có kết quả', LABS, key=preset+'_missing',
                                     placeholder='Không có, đủ 10 chỉ số',
                                     help='Ô thiếu được điền bằng trung vị mà mô hình đã học từ tập train. Không nhập 0 thay cho ô chưa biết.')
            with st.form('patient_input', border=False):
                st.html('<div class="group-label">Thông tin chung</div>')
                demographics = st.columns(2)
                age = demographics[0].number_input('Tuổi (năm)', min_value=1, max_value=120,
                                                  value=int(defaults['Age']), key=preset+'_Age')
                sex = demographics[1].selectbox('Giới tính', ['Nữ', 'Nam'], index=int(defaults['Sex']), key=preset+'_Sex')
                values = {'Age': age, 'Sex': int(sex == 'Nam')}
                st.html('<div class="group-label">10 chỉ số xét nghiệm</div>')
                columns = st.columns(2)
                for i, feature in enumerate(LABS):
                    values[feature] = columns[i % 2].number_input(
                        f'{feature} ({LAB_UNIT[feature]}) · {LAB_VN[feature]}', min_value=0.0, value=float(defaults[feature]), step=.1,
                        format='%.2f' if feature in ('CHE', 'CHOL') else '%.1f',
                        key=preset+'_'+feature, disabled=feature in missing)
                submitted = st.form_submit_button('Dự đoán', type='primary', width='stretch', icon=':material/play_arrow:')
            if submitted:
                for feature in missing:
                    values[feature] = np.nan
                try:
                    st.session_state['last_prediction'] = make_snapshot(values, binary, multi, meta, preset)
                except (ValueError, TypeError) as exc:
                    st.session_state.pop('last_prediction', None)
                    st.error(f'Đầu vào không hợp lệ: {exc}')
    result = st.session_state.get('last_prediction')
    with right:
        with st.container(border=True, key='result_panel'):
            if not result:
                st.html('<div class="empty">' + liver_img(0, 'empty-liver') + '<h3>Chưa có kết quả</h3>'
                        '<p>Bấm một hồ sơ mẫu để xem ngay, hoặc nhập ở bên trái rồi bấm <b>Dự đoán</b>.</p></div>')
                quick = st.columns(3)
                for col, name in zip(quick, ['Hồ sơ A', 'Hồ sơ B', 'Hồ sơ C']):
                    col.button(f'Thử {name}', key='quick_' + name[-1], on_click=quick_predict, args=(name,),
                               width='stretch', icon=':material/bolt:')
                st.caption('A, B, C là dữ liệu giả lập để thử ứng dụng, không phải bệnh nhân thật.')
            else:
                section('Kết quả', f'Lần dự đoán gần nhất: {result["profile"]}. Kết quả chỉ đổi khi bấm Dự đoán lại.')
                if result['disagreement']:
                    st.warning('Hai mô hình không thống nhất: một mô hình xếp vào nhóm khỏe, mô hình kia thì không. '
                               'Nên xem như hồ sơ cần kiểm tra thêm.', icon=':material/compare_arrows:')
                attention = result['binary'] == 1
                color, background = ATTENTION if attention else NORMAL
                st.html(f'<div class="verdict" style="--c:{color};--bg:{background}"><div>'
                        f'<div class="eyebrow">Nhị phân · {html.escape(binary_title)}</div>'
                        f'<div class="verdict-title">{"Cần chú ý" if attention else "Bình thường"}</div>'
                        f'<p>{"Hồ sơ khác nhóm người hiến máu khỏe." if attention else "Hồ sơ giống nhóm người hiến máu khỏe."}</p>'
                        f'</div>{gauge(result["probability"][1], color)}</div>')
                if meta.get('decision_threshold') is not None:
                    st.caption(f'Nhãn "Cần chú ý" khi xác suất ≥ {vn(meta["decision_threshold"], 1, True)}. Ngưỡng thấp để '
                               'ít bỏ sót người bệnh (tối ưu F2 trên tập train), nên xác suất dưới 50% vẫn có thể là "Cần chú ý".')
                k = result['multiclass']
                scale = ''.join(f'<div class="{"on" if i == k else ""}"></div>' for i in range(5))
                labels = ''.join(f'<span class="{"on" if i == k else ""}">{name}</span>' for i, name in enumerate(CLASS_SHORT))
                st.html(f'<div class="verdict" style="--c:{CLASS_COLOR[k]};--bg:{CLASS_BG[k]}"><div style="flex:1">'
                        f'<div class="eyebrow">5 nhóm · {html.escape(multi_title)}</div>'
                        f'<div class="verdict-title">{html.escape(CLASS_VN[k])}</div>'
                        f'<div class="verdict-source">Nhãn gốc trong bộ dữ liệu: <b>{html.escape(ORIGINAL_LABEL[k])}</b></div>'
                        f'<div class="scale">{scale}</div><div class="scale-labels">{labels}</div></div>'
                        f'<figure class="liver-fig">{liver_img(k)}<figcaption>Hình minh họa nhóm, không phải ảnh gan của người nhập</figcaption></figure></div>')
                if result['missing_features']:
                    st.info('Đã điền trung vị cho: ' + ', '.join(result['missing_features']), icon=':material/edit_note:')
                if result['outside_observed_features']:
                    st.warning('Ngoài khoảng giá trị có trong dữ liệu gốc: ' + result['outside_observed_features']
                               + '. Kết quả kém tin cậy hơn.', icon=':material/warning:')
                rows = []
                for i, probability in enumerate(result['multiclass_probability']):
                    rows.append(f'<div class="prob" style="--c:{CLASS_COLOR[i]}"><div class="prob-head{" win" if i == k else ""}">'
                                f'<span>{html.escape(CLASS_VN[i])}</span><span>{vn(probability, percent=True)}</span></div>'
                                f'<div class="prob-track"><span style="width:{probability * 100:.3f}%"></span></div></div>')
                st.markdown('**Xác suất từng nhóm** (Random Forest)')
                st.html(''.join(rows))
                st.caption('Xác suất do mô hình ước lượng trên dữ liệu học tập, không phải nguy cơ bệnh thật.')
                cols = st.columns(2)
                with cols[0].popover('Đầu vào đã dùng', icon=':material/table_view:', width='stretch'):
                    st.dataframe(pd.DataFrame([result['input']]), hide_index=True)
                    st.caption(result['run_id'])
                cols[1].download_button('Tải kết quả JSON', snapshot_json(result), file_name='hcv_atlas_result.json',
                                        mime='application/json', width='stretch', key='single_download',
                                        on_click='ignore', icon=':material/download:')
                st.download_button('Tải phiếu kết quả (in được)', report_html(result).encode('utf-8'),
                                   file_name='phieu_ket_qua_hcv_atlas.html', mime='text/html', width='stretch',
                                   key='report_download', on_click='ignore', icon=':material/print:', type='primary')
    if result and reference is not None:
        st.markdown('#### So từng chỉ số với người hiến máu khỏe')
        st.caption('Vạch xanh là khoảng 50% giữa của 533 người hiến máu trong dữ liệu; vạch màu là giá trị của hồ sơ. '
                   'Đây là mô tả dữ liệu, không phải ngưỡng chẩn đoán.')
        st.html('<div class="labs">' + ''.join(lab_tile(f, result['input'][f], reference) for f in LABS) + '</div>')

with batch_tab:
    a, b = st.columns([1, 2], gap='large')
    with a:
        with st.container(border=True, key='card_batch'):
            section('1. Chuẩn bị file', 'CSV dấu phẩy, mã UTF-8, đúng 12 cột. Giới tính: nữ = 0, nam = 1. '
                    f'Tuổi và giới tính bắt buộc; ô xét nghiệm có thể để trống. Tối đa {MAX_ROWS} hồ sơ, 2 MB. '
                    'Cũng nhận file gốc của bộ dữ liệu (có cột ID, Category, giới tính m/f).')
            template = pd.DataFrame(list(PRESETS.values()), columns=FEATURES).to_csv(index=False).encode('utf-8-sig')
            st.download_button('Tải file CSV mẫu', template, 'hcv_atlas_template.csv', 'text/csv', key='template',
                               on_click='ignore', icon=':material/download:', width='stretch')
            upload = st.file_uploader('2. Tải file lên', type=['csv'], key='batch_upload')
    with b:
        if upload is None:
            st.info('Tải file CSV mẫu, sửa số liệu rồi kéo file vào ô bên trái.', icon=':material/info:')
            st.dataframe(pd.DataFrame(list(PRESETS.values()), columns=FEATURES), hide_index=True)
        else:
            data = upload.getvalue()
            token = source_fingerprint(data)
            try:
                frame, source_labels = parse_upload(data)
                if source_labels is not None:
                    st.info('Đã nhận file dạng gốc: bỏ cột ID, đổi giới tính m/f thành 1/0, tách cột Category ra để '
                            'đối chiếu. Category không được đưa vào mô hình.', icon=':material/rule:')
                st.caption(f'{len(frame)} hồ sơ hợp lệ · {int(frame.isna().sum().sum())} ô xét nghiệm thiếu')
                st.dataframe(frame.head(10), hide_index=True)
                if st.button('Phân tích file', type='primary', key='batch_predict', icon=':material/play_arrow:'):
                    with st.spinner('Đang chạy hai mô hình…'):
                        output = prediction_table(frame, binary, multi, meta)
                        if source_labels is not None:
                            output.insert(1, 'source_category', source_labels.to_numpy())
                    st.session_state['batch_result'] = {'source': token, 'run_id': meta['run_id'], 'hashes': meta['artifact_sha256'], 'data': output}
                saved = st.session_state.get('batch_result', {})
                if saved.get('source') == token and saved.get('run_id') == meta['run_id'] and saved.get('hashes') == meta['artifact_sha256']:
                    output = saved['data']
                    st.success(f'Đã xử lý {len(output)} hồ sơ. Mô hình không học lại từ file này.', icon=':material/check_circle:')
                    x, y, z = st.columns(3)
                    x.html(stat_card('Cần chú ý', f'{int(output.binary_label.sum())}/{len(output)}', 'theo mô hình nhị phân', ATTENTION[0]))
                    y.html(stat_card('Hai mô hình bất đồng', str(int(output.models_disagree.sum())), 'nên kiểm tra thêm', '#B45309'))
                    z.html(stat_card('Có ô thiếu', str(int((output.missing_lab_count > 0).sum())), 'đã điền trung vị', '#64748B'))
                    counts = output.multiclass_label.value_counts()
                    st.html('<div class="class-chips">' + ''.join(
                        f'<span style="--c:{CLASS_COLOR[i]};--bg:{CLASS_BG[i]}">{CLASS_SHORT[i]}: {int(counts.get(i, 0))}</span>'
                        for i in range(5)) + '</div>')
                    view = pd.DataFrame({
                        'STT': output.row_number,
                        'Nhị phân': np.where(output.binary_label == 1, 'Cần chú ý', 'Bình thường'),
                        'Xác suất cần chú ý': [vn(v, 1, True) for v in output.binary_other_probability],
                        'Minh họa': [liver_thumbs()[int(i)] for i in output.multiclass_label],
                        'Nhóm (5 lớp)': [CLASS_VN[int(i)] for i in output.multiclass_label],
                        'Bất đồng': np.where(output.models_disagree, 'Có', ''),
                        'Ô thiếu': output.missing_lab_count,
                        'Ngoài khoảng dữ liệu': output.outside_observed_features})
                    if 'source_category' in output:
                        truth = output.source_category.map(CATEGORY_MAP)
                        view.insert(1, 'Nhãn trong file', [CLASS_VN[int(i)] for i in truth])
                        n = len(output)
                        if reference is not None:
                            seen = sum(key in training_rows(meta['dataset_sha256'], csv_hash) for key in row_keys(frame))
                            st.warning(f'{seen}/{n} hồ sơ trong file trùng với dữ liệu đã dùng để huấn luyện, nên tỉ lệ '
                                       'trùng nhãn dưới đây cao giả tạo và không phải đánh giá mô hình. Kết quả đánh giá '
                                       'thật nằm ở tab Mô hình & dữ liệu.', icon=':material/warning:')
                        st.caption(f'Dự đoán trùng nhãn trong file: nhị phân {int((output.binary_label == (truth != 0)).sum())}/{n}, '
                                   f'5 nhóm {int((output.multiclass_label == truth).sum())}/{n}.')
                    color_of = {**{name: CLASS_COLOR[i] for i, name in enumerate(CLASS_VN)},
                                'Cần chú ý': ATTENTION[0], 'Bình thường': NORMAL[0]}
                    styled = view.style.map(lambda v: f'color:{color_of[v]};font-weight:700' if v in color_of else '',
                                            subset=[c for c in ['Nhị phân', 'Nhóm (5 lớp)', 'Nhãn trong file'] if c in view])
                    # màu nền chỉ mang một nghĩa: dòng hai mô hình bất đồng (cần xem kỹ) tô vàng nhạt
                    styled = styled.apply(lambda row: ['background-color:#FEF9C3' if row['Bất đồng'] == 'Có' else ''] * len(row), axis=1)
                    st.dataframe(styled, hide_index=True, row_height=48,
                                 column_config={'Minh họa': st.column_config.ImageColumn('Minh họa', width='small')})
                    st.download_button('Tải CSV kết quả đầy đủ', output.to_csv(index=False).encode('utf-8-sig'),
                                       'hcv_atlas_predictions.csv', 'text/csv', key='batch_download', on_click='ignore',
                                       icon=':material/download:')
                    st.caption('File tải về giữ nguyên đầu vào và thêm nhãn, xác suất từng lớp (multiclass_probability_0…4 '
                               'theo thứ tự: hiến máu, nghi ngờ, viêm gan, xơ hóa, xơ gan), cờ thiếu và run_id.')
            except (ValueError, TypeError) as exc:
                st.error(str(exc))

with model_tab:
    perf_tab, data_tab, method_tab = st.tabs(['Hiệu năng', 'Dữ liệu', 'Phương pháp'])

with perf_tab:
    metrics = meta['metrics_test']
    report = meta['multiclass_metrics']['per_class']
    cards = st.columns(4)
    for col, card in zip(cards, [
            ('Recall nhị phân', vn(metrics['recall'], 2, True), f'Phát hiện {metrics["tp"]}/{metrics["n_positive"]} người cần chú ý', '#0F766E'),
            ('F1 nhị phân', vn(metrics['f1'], 2, True), 'Cân bằng Precision và Recall', '#0F766E'),
            ('Macro-F1 5 nhóm', vn(meta['multiclass_metrics']['macro_f1'], 2, True), 'Mỗi nhóm nặng như nhau', '#B45309'),
            ('Accuracy 5 nhóm', vn(meta['multiclass_metrics']['accuracy'], 2, True), 'Cao vì đa số là người khỏe', '#64748B')]):
        col.html(stat_card(*card))
    lo, hi = metrics['recall_95ci_clopper_pearson']
    st.warning(f'Tập test chỉ có {metrics["n_positive"]} người cần chú ý và đã được xem ở phiên bản trước. '
               f'Khoảng tin cậy 95% của Recall: {vn(lo, 1, True)} đến {vn(hi, 1, True)}. Chưa kiểm tra trên dữ liệu bên ngoài.',
               icon=':material/info:')
    a, b = st.columns(2, gap='large')
    with a:
        with st.container(border=True, key='card_cv'):
            st.markdown('#### So sánh 10 thuật toán')
            st.caption('Điểm trung bình nested CV (10 fold ngoài, chỉ trên tập train). Thanh đậm là mô hình được chọn.')
            task = st.selectbox('Bài toán', ['Nhị phân · F2', 'Đa lớp · Macro-F1'], key='cv_task')
            is_binary = task.startswith('Nhị')
            rows = pd.DataFrame(meta['binary_cv_comparison' if is_binary else 'multiclass_cv_comparison'])
            score = 'nested_f2' if is_binary else 'nested_macro_f1'
            chosen = meta['best_binary_model'] if is_binary else meta['best_multiclass_model']
            chart = rows[['model', score]].rename(columns={'model': 'Thuật toán', score: 'Điểm'})
            chart['Vai trò'] = np.where(chart['Thuật toán'] == chosen, 'Được chọn', 'Khác')
            chart['Nhãn'] = [vn(v, 3) for v in chart['Điểm']]
            bars = alt.Chart(chart).mark_bar(cornerRadiusEnd=6, height=24).encode(
                x=alt.X('Điểm:Q', scale=alt.Scale(domain=[0, 1]), title='F2' if is_binary else 'Macro-F1',
                        axis=alt.Axis(labelExpr="replace(format(datum.value, '.1f'), '.', ',')")),
                y=alt.Y('Thuật toán:N', sort=chart.sort_values('Điểm', ascending=False)['Thuật toán'].tolist(),
                        title=None, axis=alt.Axis(labelLimit=200)),
                color=alt.Color('Vai trò:N', scale=alt.Scale(domain=['Được chọn', 'Khác'], range=['#0F766E', '#B8CCC6']), legend=None))
            text = bars.mark_text(align='left', dx=5, fontWeight='bold', fontSize=13).encode(
                text='Nhãn:N', color=alt.value('#10302C'))
            st.altair_chart((bars + text).properties(height=420).configure_axis(labelFontSize=13, titleFontSize=13),
                            width='stretch')
            note = (' Bản triển khai thêm hiệu chuẩn xác suất và ngưỡng F2: nested F2 '
                    f'{vn(meta["nested_binary"]["summary"]["f2"]["mean"], 3)}.' if is_binary and meta.get('nested_binary') else '')
            st.caption(f'Chọn {chosen} vì điểm nested CV trung bình cao nhất theo luật chốt trước khi chạy. '
                       f'Tập test không được dùng để chọn.{note}')
    with b:
        with st.container(border=True, key='card_class'):
            st.markdown('#### Kết quả test từng nhóm')
            st.caption(f'{multi_title}, bài toán 5 nhóm.')
            body = ''.join(
                f'<tr style="--c:{CLASS_COLOR[i]}"><td><span class="swatch"></span>{CLASS_SHORT[i]}</td>'
                f'<td>{vn(report[name]["precision"], 2)}</td><td>{vn(report[name]["recall"], 2)}</td>'
                f'<td><div class="f1cell"><div class="f1"><span style="width:{report[name]["f1-score"] * 100:.1f}%"></span></div>'
                f'<b>{vn(report[name]["f1-score"], 2)}</b></div></td><td>{int(report[name]["support"])}</td></tr>'
                for i, name in enumerate(CLASS_NAMES))
            st.html('<table class="metric-table"><thead><tr><th>Nhóm</th><th>Precision</th><th>Recall</th>'
                    f'<th>F1</th><th>Số người</th></tr></thead><tbody>{body}</tbody></table>')
            suspect = report['Suspect Donor']
            st.caption(f'Nhóm nghi ngờ chỉ có {int(suspect["support"])} người trong test và nhận đúng '
                       f'{round(suspect["support"] * suspect["recall"])}. Accuracy cao không có nghĩa mọi nhóm đều tốt.')
            nested_info = meta.get('nested_binary') or {}
            nested = nested_info.get('summary', {}).get('recall')
            if nested:
                st.metric('Nested train CV · Recall', vn(nested['mean'], 2, True), border=True)
                st.caption(f'± {vn(nested["std"] * 100, 2)} điểm phần trăm (SD mẫu) giữa {nested_info["outer_folds"]} outer fold '
                           'của đúng pipeline triển khai; không phải khoảng tin cậy.')
            else:
                st.info('Bộ kết quả này chưa có nested CV nhị phân. Không dùng điểm tuning thay cho đánh giá vòng ngoài.')
    with st.expander('Ma trận nhầm lẫn · ROC · Precision–Recall', icon=':material/grid_on:'):
        cols = st.columns(2)
        for i, name in enumerate(['confusion_matrix.png', 'confusion_matrix_multiclass.png', 'roc_curve.png', 'precision_recall_curve.png']):
            path = RUNTIME/'Figures'/name.replace('.png', '_vi.png')   # bản nhãn tiếng Việt, vẽ từ cùng kết quả đã lưu
            if not path.exists():
                path = RUNTIME/'Figures'/name
            if path.exists():
                cols[i % 2].image(str(path), width='stretch')
            else:
                cols[i % 2].info('Chưa có biểu đồ: ' + name)
    with st.expander('Tham số tốt nhất và quy tắc chọn', icon=':material/tune:'):
        st.write(meta['selection_rule'])
        st.json({'binary': meta['best_hyperparameters'], 'multiclass': meta['best_multiclass_hyperparameters']})

with data_tab:
    if raw is None:
        st.error('Không đọc được dữ liệu nguồn đã kiểm chứng: ' + data_error)
    else:
        cols = st.columns(4)
        for col, card in zip(cols, [('Số người', str(len(raw)), 'UCI HCV data'), ('Đặc trưng', str(len(FEATURES)), 'tuổi, giới tính, 10 xét nghiệm'),
                                    ('Nhóm', str(raw.Category.nunique()), 'từ hiến máu đến xơ gan'),
                                    ('Ô thiếu', str(int(raw[FEATURES].isna().sum().sum())),
                                     'nhiều nhất ở ' + ' và '.join(raw[FEATURES].isna().sum().nlargest(2).index))]):
            col.html(stat_card(*card))
        a, b = st.columns(2, gap='large')
        codes = raw.Category.map(CATEGORY_MAP)
        with a, st.container(border=True, key='card_dist'):
            st.markdown('#### Số người mỗi nhóm')
            dist = pd.DataFrame({'Nhóm': CLASS_VN, 'Số người': [int((codes == i).sum()) for i in range(5)]})
            bars = alt.Chart(dist).mark_bar(cornerRadiusEnd=6, height=26).encode(
                x=alt.X('Số người:Q'), y=alt.Y('Nhóm:N', sort=CLASS_VN, title=None, axis=alt.Axis(labelLimit=220)),
                color=alt.Color('Nhóm:N', scale=alt.Scale(domain=CLASS_VN, range=CLASS_COLOR), legend=None))
            st.altair_chart((bars + bars.mark_text(align='left', dx=5, fontWeight='bold').encode(
                text='Số người:Q', color=alt.value('#10302C'))).properties(height=230).configure_axis(labelFontSize=13),
                width='stretch')
            st.caption(f'Người hiến máu khỏe chiếm {vn((codes == 0).mean(), 1, True)}, nên phải xem Macro-F1 và từng nhóm.')
        with b, st.container(border=True, key='card_missing'):
            st.markdown('#### Ô thiếu theo chỉ số')
            missing_counts = raw[FEATURES].isna().sum()
            st.bar_chart(missing_counts[missing_counts > 0], color='#B45309', horizontal=True)
            st.caption('Dữ liệu gốc giữ nguyên. Khi dự đoán, ô thiếu được điền bằng trung vị đã học từ tập train.')
        with st.container(border=True, key='card_explore'):
            st.markdown('#### Khám phá một đặc trưng')
            feature = st.selectbox('Đặc trưng', FEATURES, key='explore_feature')
            a, b = st.columns([1.1, 1.6], gap='large')
            if feature == 'Sex':
                a.dataframe(pd.crosstab(raw.Category, raw.Sex), width='stretch')
                b.bar_chart(pd.crosstab(raw.Sex, raw.Category))
            else:
                summary = raw.groupby(codes)[feature].describe()[['count', '25%', '50%', '75%']]
                summary = summary.astype({'count': int}).map(lambda v: v if isinstance(v, (int, np.integer)) else lab_number(v))
                summary.index = [CLASS_SHORT[i] for i in summary.index]
                a.dataframe(summary.rename(columns={'count': 'Số người', '25%': 'Q1', '50%': 'Trung vị', '75%': 'Q3'}),
                            width='stretch')
                box = pd.DataFrame({'Nhóm': [CLASS_VN[i] for i in codes], feature: raw[feature]}).dropna()
                # Log axis only for strongly right-skewed labs (ALT, AST, BIL, CREA, GGT…), never for age.
                skewed = feature in LABS and box[feature].skew() > 1 and (box[feature] > 0).all()
                b.altair_chart(alt.Chart(box).mark_boxplot(size=26, extent=1.5).encode(
                    x=alt.X(f'{feature}:Q', title=feature + (' (thang log)' if skewed else ''),
                            scale=alt.Scale(type='log' if skewed else 'linear')),
                    y=alt.Y('Nhóm:N', sort=CLASS_VN, title=None, axis=alt.Axis(labelLimit=220)),
                    color=alt.Color('Nhóm:N', scale=alt.Scale(domain=CLASS_VN, range=CLASS_COLOR), legend=None)
                ).properties(height=260), width='stretch')
            st.caption('Khoảng giá trị trong dữ liệu không phải khoảng xét nghiệm bình thường hay ngưỡng chẩn đoán.')
        with st.expander('Quan hệ giữa hai đặc trưng', icon=':material/scatter_plot:'):
            numeric_features = [f for f in FEATURES if f != 'Sex']
            selectors = st.columns(2)
            feature_x = selectors[0].selectbox('Trục ngang', numeric_features,
                                              index=numeric_features.index('ALT'), key='scatter_x')
            feature_y = selectors[1].selectbox('Trục dọc', numeric_features,
                                              index=numeric_features.index('AST'), key='scatter_y')
            if feature_x == feature_y:
                st.info('Chọn hai đặc trưng khác nhau để xem mối quan hệ.')
            else:
                pairs = pd.DataFrame({feature_x: raw[feature_x], feature_y: raw[feature_y],
                                      'Nhóm': [CLASS_VN[i] for i in codes]}).dropna()
                st.altair_chart(alt.Chart(pairs).mark_circle(size=55, opacity=.75).encode(
                    x=alt.X(f'{feature_x}:Q', scale=alt.Scale(type='log')), y=alt.Y(f'{feature_y}:Q', scale=alt.Scale(type='log')),
                    color=alt.Color('Nhóm:N', scale=alt.Scale(domain=CLASS_VN, range=CLASS_COLOR)),
                    tooltip=['Nhóm', feature_x, feature_y]).properties(height=380), width='stretch')
                st.caption(f'{len(pairs)}/{len(raw)} cặp đủ dữ liệu; hệ số tương quan Pearson r = '
                           f'{vn(pairs[feature_x].corr(pairs[feature_y]), 3)} (tính trên giá trị gốc, trục vẽ theo thang log). '
                           'Tương quan không phải nhân quả.')
        with st.expander('Xem dữ liệu gốc và nguồn', icon=':material/database:'):
            st.dataframe(raw.head(20), hide_index=True)
            st.markdown('[UCI HCV data](https://archive.ics.uci.edu/dataset/571/hcv+data) · '
                        '[Kaggle được gợi ý trong đề bài](https://www.kaggle.com/datasets/fedesoriano/hepatitis-c-dataset)')
            st.caption('CSV được kiểm mã băm SHA-256 khi mở ứng dụng.')

with method_tab:
    a, b = st.columns(2, gap='large')
    with a:
        with st.container(border=True, key='card_guide'):
            st.markdown('#### Dùng ứng dụng trong 3 bước')
            st.markdown('**1. Nhập hồ sơ.** Chọn hồ sơ mẫu hoặc tự nhập 12 đặc trưng. Chỉ số nào chưa có thì đánh dấu thiếu, không nhập 0.\n\n'
                        '**2. Bấm Dự đoán.** Ứng dụng đưa hồ sơ qua hai Pipeline đã lưu. Mô hình không học lại từ dữ liệu nhập.\n\n'
                        '**3. Đọc và lưu kết quả.** Xem hai nhận định, xác suất từng nhóm, so sánh với người khỏe. Tải JSON hoặc CSV để lưu.')
        with st.expander('Nhãn và cách mã hóa', expanded=True, icon=':material/label:'):
            st.dataframe(pd.DataFrame({'Mã': range(5), 'Nhãn gốc': CLASS_NAMES, 'Hiển thị': CLASS_VN}), hide_index=True)
            st.caption('Nhị phân: mã 0 là bình thường, mọi mã khác là cần chú ý.')
    with b:
        with st.container(border=True, key='card_pipeline'):
            st.markdown('#### Pipeline đang chạy')
            st.markdown(f'**{binary_title} · nhị phân**  \n{pipeline_description(binary)}. Chọn theo F2 nested CV trên tập train.\n\n'
                        f'**{multi_title} · 5 nhóm**  \n{pipeline_description(multi)}. Chọn theo Macro-F1 nested CV trên tập train.')
            nb = meta.get('nested_binary') or {}
            nm = meta.get('nested_multiclass') or {}
            if nb.get('summary') and nm.get('summary'):
                st.markdown(f'**Nested CV**  \nNhị phân: {nb["outer_folds"]} outer × {nb["inner_folds"]} inner; '
                            f'đa lớp: {nm["outer_folds"]} outer × {nm["inner_folds"]} inner trên train. '
                            '10 họ thuật toán; mỗi họ chọn lại tham số trong inner fold, họ được chọn có điểm vòng ngoài '
                            'trung bình cao nhất.')
            else:
                st.info('Bộ kết quả chưa có đủ nested CV cho cả hai bài toán; cần chạy đầy đủ trước khi cập nhật báo cáo.')
        with st.expander('Giới hạn của kết quả', expanded=True, icon=':material/report:'):
            st.markdown('- Chưa kiểm tra trên dữ liệu độc lập bên ngoài.\n'
                        '- Tập test cố định đã được xem ở phiên bản trước.\n'
                        '- Nhóm hiếm có rất ít người; xác suất nhị phân đã hiệu chuẩn trên train nhưng không phải nguy cơ y khoa; xác suất 5 nhóm chưa hiệu chuẩn.\n'
                        '- Nhãn trong dữ liệu không phải chẩn đoán y khoa.')
    with st.expander('Xem cách sáu thuật toán tính ra kết quả', icon=':material/function:'):
        lab_path = RUNTIME / 'Results/algorithm_walkthrough.json'
        try:
            lesson = json.loads(lab_path.read_text(encoding='utf-8'))
            if lesson['run_id'] != meta['run_id'] or lesson['artifact_sha256'] != meta['artifact_sha256']:
                raise ValueError('Ví dụ tính toán chưa khớp bộ mô hình đang nạp.')
            for name, expected_hash in lesson['protected_file_sha256_after'].items():
                if hashlib.sha256((RUNTIME / name).read_bytes()).hexdigest() != expected_hash:
                    raise ValueError('Nguồn của ví dụ tính toán đã thay đổi.')
        except (OSError, ValueError, KeyError) as exc:
            st.info(f'Chưa có ví dụ đồng bộ: {exc} Chạy Code/algorithm_walkthrough.py để cập nhật.')
        else:
            labels = {'logistic_regression': 'Logistic Regression', 'gaussian_naive_bayes': 'Gaussian Naive Bayes',
                      'knn': 'KNN', 'decision_tree': 'Decision Tree', 'svm': 'SVM', 'random_forest': 'Random Forest'}
            algorithm = st.selectbox('Thuật toán', list(labels), format_func=labels.get, key='lesson_algorithm')
            details = lesson['algorithms'][algorithm]
            st.caption('Cùng hồ sơ B. LR, NB, KNN, Decision Tree là mô hình minh họa chỉ học trên train; SVM và RF là mô hình đã lưu.')
            for step in details['hand_steps']:
                st.write('• ' + step)
            if algorithm == 'knn':
                st.dataframe(pd.DataFrame(details['neighbors']), hide_index=True)
            elif algorithm == 'decision_tree':
                st.dataframe(pd.DataFrame(details['path']), hide_index=True)
            elif algorithm == 'logistic_regression':
                st.dataframe(pd.DataFrame(details['feature_contributions']), hide_index=True)

st.html('<div class="footer"><span>HCV Atlas · Nhóm 03 · HUIT</span>'
        '<span>Ứng dụng phục vụ học tập, không dùng để chẩn đoán</span></div>')
