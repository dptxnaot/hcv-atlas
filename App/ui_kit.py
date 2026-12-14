"""Giao diện HCV Atlas 4.2 (nền giao diện của TV3, ghép chức năng bản chính): thông báo theo từng ô, tên lớp và các khối HTML.

Module này chỉ xử lý trình bày. Nó không nạp mô hình, không tiền xử lý và không tính lại kết quả:
mọi dự đoán vẫn đi qua `project_core.predict_records` như trước.
"""
from pathlib import Path
import base64
import html
import math
import sys

import numpy as np

CODE_DIR = Path(__file__).resolve().parents[1] / 'Code'
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))
from project_core import FEATURES, CATEGORY_MAP

LABS = FEATURES[2:]
DISCLAIMER_SHORT = 'Ứng dụng học tập · Không dùng để chẩn đoán'

# Đơn vị theo Bảng 3.1 của báo cáo.
UNITS = {'Age': 'tuổi', 'ALB': 'g/L', 'ALP': 'U/L', 'ALT': 'U/L', 'AST': 'U/L', 'BIL': 'µmol/L',
         'CHE': 'kU/L', 'CHOL': 'mmol/L', 'CREA': 'µmol/L', 'GGT': 'U/L', 'PROT': 'g/L'}
LAB_VN = {'ALB': 'Albumin', 'ALP': 'Phosphatase kiềm', 'ALT': 'Men gan ALT', 'AST': 'Men gan AST',
          'BIL': 'Bilirubin', 'CHE': 'Cholinesterase', 'CHOL': 'Cholesterol', 'CREA': 'Creatinine',
          'GGT': 'Gamma-GT', 'PROT': 'Protein toàn phần'}
FEATURE_HELP = {
    'Age': 'Tuổi, số nguyên từ 1 đến 120.',
    'ALB': 'Albumin: protein huyết tương do gan tổng hợp.',
    'ALP': 'Alkaline phosphatase: enzym có ở gan, đường mật và xương.',
    'ALT': 'Alanine aminotransferase: enzym có nhiều trong tế bào gan.',
    'AST': 'Aspartate aminotransferase: enzym có ở gan và cơ.',
    'BIL': 'Bilirubin toàn phần: sắc tố mật.',
    'CHE': 'Cholinesterase: enzym do gan sản xuất.',
    'CHOL': 'Cholesterol toàn phần trong máu.',
    'CREA': 'Creatinine: chỉ số thường dùng khi đánh giá chức năng thận.',
    'GGT': 'Gamma-glutamyl transferase: enzym gan - mật.',
    'PROT': 'Protein toàn phần trong huyết thanh.',
}

# Năm lớp theo đúng thứ tự CATEGORY_MAP của project_core (mã 0-4). `source` là nhãn gốc của bộ dữ liệu.
CLASSES = [
    {'code': 0, 'source': '0=Blood Donor', 'title': 'Người hiến máu khỏe', 'short': 'Khỏe',
     'tone': 'ref', 'color': '#15803D', 'bg': '#DCFCE7'},
    {'code': 1, 'source': '0s=suspect Blood Donor', 'title': 'Hiến máu – nghi ngờ', 'short': 'Nghi ngờ',
     'tone': 'watch', 'color': '#B45309', 'bg': '#FEF3C7'},
    {'code': 2, 'source': '1=Hepatitis', 'title': 'Viêm gan (Hepatitis)', 'short': 'Viêm gan',
     'tone': 'alert', 'color': '#C2410C', 'bg': '#FFEDD5'},
    {'code': 3, 'source': '2=Fibrosis', 'title': 'Xơ hóa gan (Fibrosis)', 'short': 'Xơ hóa',
     'tone': 'alert', 'color': '#B91C1C', 'bg': '#FEE2E2'},
    {'code': 4, 'source': '3=Cirrhosis', 'title': 'Xơ gan (Cirrhosis)', 'short': 'Xơ gan',
     'tone': 'alert', 'color': '#881337', 'bg': '#FFE4E6'},
]
if [c['source'] for c in CLASSES] != list(CATEGORY_MAP) or [CATEGORY_MAP[c['source']] for c in CLASSES] != list(range(5)):
    raise ValueError('Tên lớp trong giao diện không khớp CATEGORY_MAP của project_core; cần cập nhật ui_kit.CLASSES.')

BINARY = {
    0: {'title': 'Bình thường', 'detail': 'Lớp 0 · giống nhóm người hiến máu khỏe (0=Blood Donor)', 'color': '#15803D', 'bg': '#DCFCE7'},
    1: {'title': 'Cần chú ý', 'detail': 'Lớp 1 · gồm bốn nhãn gốc còn lại (0s, 1, 2, 3)', 'color': '#C2410C', 'bg': '#FFEDD5'},
}


def vn(value, digits=1, percent=False):
    """Số kiểu Việt Nam: dấu phẩy thập phân."""
    text = f'{value * 100:.{digits}f}%' if percent else f'{value:.{digits}f}'
    return text.replace('.', ',')


def lab_number(value):
    return f'{value:.2f}'.rstrip('0').rstrip('.').replace('.', ',')


# ---------------------------------------------------------------- kiểm tra từng ô nhập

def parse_number(text):
    """Chuỗi -> số thực. Nhận dấu phẩy hoặc dấu chấm thập phân. Trả (giá trị, mã lỗi hoặc None)."""
    cleaned = (text or '').strip().replace(',', '.')
    if cleaned == '':
        return None, 'empty'
    try:
        value = float(cleaned)
    except ValueError:
        return None, 'not_number'
    if math.isnan(value):
        return None, 'not_number'
    if math.isinf(value):
        return None, 'not_finite'
    return value, None


def field_state(feature, raw_text, ranges):
    """Trạng thái một ô: ok / error / missing / outside, kèm thông báo cụ thể và giá trị đã đọc."""
    value, problem = parse_number(raw_text)
    if feature == 'Age':
        if problem == 'empty':
            return {'status': 'error', 'message': 'Tuổi là trường bắt buộc.', 'value': None}
        if problem or value != int(value) or not 1 <= value <= 120:
            return {'status': 'error', 'message': 'Tuổi phải là số nguyên từ 1 đến 120.', 'value': None}
        value = int(value)
    else:
        if problem == 'empty':
            return {'status': 'missing', 'message': 'Chưa nhập giá trị. Mô hình sẽ dùng trung vị của tập train.',
                    'value': np.nan}
        if problem == 'not_number':
            return {'status': 'error', 'message': f'{feature} phải là số.', 'value': None}
        if problem == 'not_finite':
            return {'status': 'error', 'message': f'{feature} phải là số hữu hạn.', 'value': None}
        if value < 0:
            return {'status': 'error', 'message': f'{feature} không được âm.', 'value': None}
        if value > float(np.finfo(np.float32).max):
            return {'status': 'error', 'message': f'{feature} vượt giới hạn số của mô hình.', 'value': None}
    bounds = (ranges or {}).get(feature)
    if bounds and not bounds['min'] <= value <= bounds['max']:
        return {'status': 'outside', 'value': value,
                'message': f'Ngoài miền train ({lab_number(bounds["min"])}–{lab_number(bounds["max"])} {UNITS[feature]}). '
                           'Đây là miền dữ liệu đã học, không phải ngưỡng y khoa; kết quả kém tin cậy hơn.'}
    return {'status': 'ok', 'message': '', 'value': value}


def read_form(texts, sex_label, ranges):
    """Gộp 11 ô văn bản và giới tính thành đầu vào. Báo đồng thời mọi lỗi."""
    states = {feature: field_state(feature, texts.get(feature, ''), ranges) for feature in FEATURES if feature != 'Sex'}
    states['Sex'] = {'status': 'ok', 'message': '', 'value': int(sex_label == 'Nam')}
    values = {feature: states[feature]['value'] for feature in FEATURES}
    return {
        'values': values, 'states': states,
        'errors': [(f, s['message']) for f, s in states.items() if s['status'] == 'error'],
        'missing': [f for f, s in states.items() if s['status'] == 'missing'],
        'outside': [f for f, s in states.items() if s['status'] == 'outside'],
    }


ICON_CHAR = {'error': '!', 'missing': '!', 'outside': 'i', 'ok': '✓'}


def field_message_html(feature, state):
    """Dòng thông báo dưới ô nhập. Luôn có chữ và biểu tượng, không chỉ dựa vào màu."""
    if state['status'] == 'ok':
        return ''
    role = 'alert' if state['status'] == 'error' else 'status'
    return (f'<div class="fmsg {state["status"]}" role="{role}"><span class="ico" aria-hidden="true">'
            f'{ICON_CHAR[state["status"]]}</span><span>{html.escape(state["message"])}</span></div>')


def field_css(states):
    """Viền đỏ, vàng hoặc xanh dương cho đúng ô có trạng thái. Mỗi ô nằm trong container có key `field_<tên>`."""
    colors = {'error': '#B3261E', 'missing': '#B45309', 'outside': '#1D5FA8'}
    rules = [f'.st-key-field_{f} [data-testid="stTextInputRootElement"]{{border:2px solid {colors[s["status"]]}!important;}}'
             for f, s in states.items() if s['status'] in colors]
    return '<style>' + ''.join(rules) + '</style>' if rules else ''


# ---------------------------------------------------------------- xác suất theo classes_

def map_probabilities(classes, probabilities):
    """Ghép từng xác suất với mã lớp theo đúng thứ tự `classes_` của mô hình. Trả danh sách (mã, xác suất)."""
    codes = [int(c) for c in classes]
    values = list(probabilities)
    if len(codes) != len(values):
        raise ValueError('Số xác suất không khớp số lớp của mô hình')
    return list(zip(codes, [float(v) for v in values]))


def svm_notice(label, attention_probability, threshold=None):
    """SVM bản triển khai gán nhãn bằng ngưỡng F2 trên xác suất đã hiệu chuẩn. Giải thích khi xác suất dưới 50%
    mà nhãn vẫn là "Cần chú ý", để người xem không hiểu nhầm."""
    if attention_probability is None or threshold is None:
        return None
    if label == 1 and attention_probability < 0.5:
        return (f'Nhãn "Cần chú ý" khi xác suất ≥ {vn(threshold, 1, True)} (ngưỡng tối ưu F2 trên tập train, để ít bỏ sót '
                'người bệnh), nên xác suất dưới 50% vẫn có thể là "Cần chú ý".')
    return None


# ---------------------------------------------------------------- hình gan và khối kết quả

# Bộ hình của TV3 đã sửa (nguồn và cách sửa ghi trong assets/liver/NGUON_ANH.txt)
LIVER_ART = {
    0: ('healthy.png', 'Minh họa nhóm người hiến máu khỏe'),
    1: ('healthy.png', 'Minh họa nhóm nghi ngờ (dùng hình gan khỏe)'),
    2: ('hepatitis.png', 'Minh họa viêm gan'),
    3: ('fibrosis.png', 'Minh họa xơ hóa gan'),
    4: ('cirrhosis.png', 'Minh họa xơ gan'),
}


def liver_img(size=150, code=None):
    filename, label = LIVER_ART[0] if code is None else LIVER_ART[code]
    path = Path(__file__).resolve().parent / 'assets' / 'liver' / filename
    data = base64.b64encode(path.read_bytes()).decode('ascii')
    alt = 'Hình minh họa gan' if code is None else label
    return f'<img class="liver" src="data:image/png;base64,{data}" alt="{alt}" width="{size}">'


def triangle_icon():
    return '<span class="tri" aria-hidden="true"><b>!</b></span>'


def check_icon():
    return '<span class="okmark" aria-hidden="true">✓</span>'


def hero_result_html(code, seq, model_name='Random Forest', secondary=False):
    """Thẻ kết quả 5 nhóm của Random Forest. secondary=True khi bất đồng với SVM: thẻ nhạt và nhỏ hơn thẻ SVM (mô hình chính)."""
    info = CLASSES[code]
    flagged = code != 0
    badge = (f'<div class="flag">{triangle_icon()}<span>Khác nhóm người hiến máu khỏe</span></div>' if flagged
             else f'<div class="flag ok">{check_icon()}<span>Giống nhóm người hiến máu khỏe</span></div>')
    note = (f'Đây là lớp dự đoán của mô hình {html.escape(model_name)} từ 12 chỉ số đã nhập, không phải chẩn đoán '
            'và không suy ra tình trạng của người nhập.')
    eyebrow = f'{html.escape(model_name)} · 5 lớp' + (' · mô hình phụ, bất đồng với SVM' if secondary else '')
    return (f'<section class="result-card tone-{info["tone"]}{" secondary" if secondary else ""}" data-seq="{seq}" aria-label="Kết quả {html.escape(model_name)}">'
            f'<div class="rc-body"><div class="eyebrow">{eyebrow}</div>'
            f'{badge}<div class="rc-title">{html.escape(info["title"])}</div>'
            f'<div class="rc-source">Nhãn gốc: {html.escape(info["source"])}</div>'
            f'<p class="rc-note">{html.escape(note)}</p></div>'
            f'<div class="rc-art">{liver_img(code=code)}<small>{LIVER_ART[code][1]}</small></div>'
            f'<div class="rc-foot">{DISCLAIMER_SHORT}</div></section>')


def prob_row(label, probability, color, win=False, detail=''):
    pct = vn(probability, 1, True)   # 1 chữ số thập phân, cùng cách ghi với báo cáo và slide
    sub = f'<small>{html.escape(detail)}</small>' if detail else ''
    return (f'<div class="prob" style="--c:{color}"><div class="prob-head{" win" if win else ""}">'
            f'<span>{html.escape(label)}{sub}</span><b>{pct}</b></div>'
            f'<div class="prob-track" role="img" aria-label="{html.escape(label)} {pct}">'
            f'<span style="width:{probability * 100:.3f}%"></span></div></div>')


def gauge(probability, color):
    """Vòng xác suất cần chú ý (CSS conic-gradient, vì st.html lọc bỏ SVG)."""
    return (f'<div class="ring" role="img" aria-label="Xác suất cần chú ý {vn(probability, percent=True)}" '
            f'style="background:conic-gradient({color} {probability * 100:.2f}%, #E6EEF3 0)">'
            f'<div><b style="color:{color}">{vn(probability, percent=True)}</b><small>cần chú ý</small></div></div>')


def svm_card_html(label, probabilities, seq, model_name='SVM', threshold=None):
    """Thẻ SVM nhị phân: nhãn, vòng xác suất cần chú ý (đã hiệu chuẩn) và giải thích ngưỡng."""
    info = BINARY[label]
    p1 = dict(probabilities).get(1) if probabilities else None
    ring = gauge(p1, info['color']) if p1 is not None else ''
    text = svm_notice(label, p1, threshold)
    notice = (f'<div class="notice info"><span class="ico" aria-hidden="true">i</span><div>{html.escape(text)}</div></div>'
              if text else '')
    sub = 'Hồ sơ khác nhóm người hiến máu khỏe.' if label == 1 else 'Hồ sơ giống nhóm người hiến máu khỏe.'
    return (f'<section class="model-card svm-card" style="--c:{info["color"]};--bg:{info["bg"]}" data-seq="{seq}" aria-label="Kết quả {html.escape(model_name)}">'
            f'<div class="svm-row"><div><div class="eyebrow">{html.escape(model_name)} · Nhị phân · mô hình chính</div>'
            f'<div class="mc-label" style="--c:{info["color"]};--bg:{info["bg"]}">{html.escape(info["title"])}</div>'
            f'<div class="rc-source">{sub} {html.escape(info["detail"])}</div></div>{ring}</div>{notice}</section>')


def rf_card_html(label, probabilities, seq, model_name='Random Forest'):
    """Thẻ xác suất năm lớp của Random Forest; ẩn phần xác suất nếu mô hình không cung cấp."""
    if not probabilities:
        body = '<p class="rc-note">Chưa có dữ liệu xác suất cho mô hình này.</p>'
    else:
        body = ''.join(prob_row(CLASSES[code]['title'], p, CLASSES[code]['color'], win=code == label,
                                detail=CLASSES[code]['source'])
                       for code, p in probabilities)
    return (f'<section class="model-card" data-seq="{seq}" aria-label="Xác suất {html.escape(model_name)}">'
            f'<div class="eyebrow">{html.escape(model_name)} · Xác suất năm lớp</div>{body}'
            '<p class="rc-note">Xác suất là ước lượng của mô hình trên dữ liệu học tập, không phải nguy cơ bệnh thật.</p>'
            '</section>')


# ---------------------------------------------------------------- bảng so sánh hai mô hình

NO_DATA = 'Chưa có dữ liệu'


def comparison_metrics(meta):
    """Accuracy, Precision, Recall, F1 thực tế của hai mô hình. Thiếu số nào ghi 'Chưa có dữ liệu'."""
    binary = meta.get('metrics_test') or {}
    multi = meta.get('multiclass_metrics') or {}
    macro = (multi.get('per_class') or {}).get('macro avg') or {}

    def fmt(value):
        return NO_DATA if value is None else vn(value, 2, True)

    return [
        ('Accuracy', fmt(binary.get('accuracy')), fmt(multi.get('accuracy'))),
        ('Precision', fmt(binary.get('precision')), fmt(macro.get('precision'))),
        ('Recall', fmt(binary.get('recall')), fmt(macro.get('recall'))),
        ('F1', fmt(binary.get('f1')), fmt(macro.get('f1-score'))),
    ]
