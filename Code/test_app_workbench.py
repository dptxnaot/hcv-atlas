"""Regression tests for CSV inference, snapshots, version checks and UI persistence."""
from pathlib import Path
import hashlib
import json
import sys
import tempfile
import shutil
import os
import subprocess
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest
from project_core import RUNTIME, FEATURES, PRESETS, load_artifacts, predict_records

sys.path.insert(0, str(RUNTIME/'App'))
from workbench import parse_csv, parse_upload, prediction_table, make_snapshot, snapshot_json, MAX_BYTES, MAX_ROWS, APP_VERSION
from project_core import load_dataset


def main():
    checks=[]
    def passed(message):
        checks.append(message);print('PASS',message,flush=True)
    def rejected(data):
        try:parse_csv(data)
        except (ValueError,TypeError):return
        raise AssertionError('Invalid CSV accepted')
    # A prior test imported project_core before workbench, masking its broken
    # standalone import. Exercise a fresh process from an unrelated folder.
    with tempfile.TemporaryDirectory() as temporary:
        standalone = subprocess.run(
            [sys.executable, '-B', str(RUNTIME/'App/workbench.py')],
            cwd=temporary, capture_output=True, text=True, encoding='utf-8', timeout=45)
        assert standalone.returncode == 0, standalone.stderr
    binary,multi,meta=load_artifacts()
    original_hashes={n:hashlib.sha256((RUNTIME/'Models'/n).read_bytes()).hexdigest() for n in meta['artifact_sha256']}
    frame=pd.DataFrame(list(PRESETS.values()),columns=FEATURES)
    content=frame.to_csv(index=False).encode('utf-8-sig')
    parsed=parse_csv(content)
    pd.testing.assert_frame_equal(parsed,frame.astype(float))
    pd.testing.assert_frame_equal(parse_csv(frame[FEATURES[::-1]].to_csv(index=False).encode()),parsed)
    passed('Standalone CSV helper imports; UTF-8 BOM and reordered columns preserve feature values')
    out=prediction_table(parsed,binary,multi,meta)
    for i,record in enumerate(PRESETS.values()):
        single=predict_records(pd.DataFrame([record]),binary,multi)
        assert out.iloc[i].binary_label==int(single['binary'][0])
        assert out.iloc[i].multiclass_label==int(single['multiclass'][0])
        np.testing.assert_allclose(out.iloc[i].binary_other_probability,single['binary_probability'][0,1])
        np.testing.assert_allclose([out.iloc[i][f'multiclass_probability_{j}'] for j in range(5)],single['multiclass_probability'][0])
    passed('Batch labels and every probability match single-record inference')
    values=dict(PRESETS['Hồ sơ B']);values['ALT']=np.nan;values['Age']=120
    snapshot=make_snapshot(values,binary,multi,meta,'Test')
    decoded=json.loads(snapshot_json(snapshot))
    assert decoded['input']['ALT'] is None and decoded['missing_features']==['ALT']
    assert 'Age' in decoded['outside_observed_features']
    assert decoded['run_id']==meta['run_id'] and decoded['artifact_sha256']==original_hashes
    passed('Strict JSON preserves missing values, source inputs, out-of-range flags and model provenance')
    for bad in [b'',b'Age,Sex\n30,1',frame.assign(Category=0).to_csv(index=False).encode(),
                frame.assign(Sex=.4).to_csv(index=False).encode(),frame.assign(AST=-1).to_csv(index=False).encode(),
                frame.assign(Age=np.nan).to_csv(index=False).encode(),frame.assign(AST=np.inf).to_csv(index=False).encode(),
                frame.assign(GGT='bad').to_csv(index=False).encode(),b'\xff\xfe',b'x'*(MAX_BYTES+1),
                (','.join(FEATURES)+'\n'+','.join(['1']*13)).encode(),
                (','.join(FEATURES[:-1]+['Age'])+'\n'+','.join(['1']*12)).encode()]:
        rejected(bad)
    many=pd.concat([frame]*(MAX_ROWS//3+1),ignore_index=True)
    rejected(many.iloc[:MAX_ROWS+1].to_csv(index=False).encode())
    assert len(parse_csv(many.iloc[:MAX_ROWS].to_csv(index=False).encode()))==MAX_ROWS
    passed(f'Malformed, duplicate, wrong-type, invalid, oversized and {MAX_ROWS+1}-row CSV rejected; {MAX_ROWS} rows accepted')
    source=(RUNTIME/'Data/HepatitisCdata.csv').read_bytes()
    features,labels=parse_upload(source)
    _,X_all,_,y_all=load_dataset()
    pd.testing.assert_frame_equal(features.reset_index(drop=True),X_all.reset_index(drop=True))
    assert labels.map({'0=Blood Donor':0,'0s=suspect Blood Donor':1,'1=Hepatitis':2,'2=Fibrosis':3,'3=Cirrhosis':4}).tolist()==y_all.tolist()
    assert parse_upload(content)[1] is None
    for bad in [source.replace(b'"m"',b'"x"',1),source.replace(b'"0=Blood Donor"',b'"Donor"',1),
                source.replace(b'"Category"',b'"Label"',1)]:
        try:parse_upload(bad)
        except ValueError:continue
        raise AssertionError('Invalid original-format CSV accepted')
    passed('Original UCI/Kaggle layout accepted: ID dropped, Sex m/f mapped, Category kept apart and never used as a feature')
    all_missing=frame.copy();all_missing[FEATURES[2:]]=np.nan
    assert prediction_table(parse_csv(all_missing.to_csv(index=False).encode()),binary,multi,meta).missing_lab_count.tolist()==[10,10,10]
    passed('All missing labs use the fitted pipelines and retain missingness flags')
    with tempfile.TemporaryDirectory() as temporary:
        folder=Path(temporary)
        for file in ['model_metadata.json',*original_hashes]:shutil.copy2(RUNTIME/'Models'/file,folder/file)
        for hashes in [None,{}, {'best_model_binary.pkl':original_hashes['best_model_binary.pkl']},dict(original_hashes,bad='0'*64),dict(original_hashes,**{'best_model_binary.pkl':'invalid'})]:
            bad=dict(meta);bad['artifact_sha256']=hashes
            (folder/'model_metadata.json').write_text(json.dumps(bad),encoding='utf-8')
            try:load_artifacts(folder)
            except ValueError:pass
            else:raise AssertionError('Missing/invalid checksum accepted')
    passed('Missing, partial, unexpected or invalid model checksums rejected')
    at=AppTest.from_file(str(RUNTIME/'App/app.py'),default_timeout=45).run();assert not at.exception
    assert list(at.radio(key='nav').options)!=[] and at.session_state['nav']=='home'
    for page in ['home','predict','batch','compare','model','guide']:   # six sidebar pages render
        at.radio(key='nav').set_value(page).run();assert not at.exception and not at.error,page
    at.radio(key='nav').set_value('model').run()
    assert [tab.label for tab in at.tabs]==['Hiệu năng','Dữ liệu','Phương pháp']
    at.radio(key='nav').set_value('predict').run()
    at.selectbox(key='preset').select('Hồ sơ B').run()
    at.button[0].click().run();assert not at.exception
    saved=at.session_state['last_prediction']
    at.radio(key='nav').set_value('model').run()
    at.selectbox(key='cv_task').select('Đa lớp · Macro-F1').run()
    at.selectbox(key='explore_feature').select('Sex').run()
    assert not at.exception and at.session_state['last_prediction']==saved
    at.radio(key='nav').set_value('predict').run()
    assert {'single_download','report_download'} <= {d.key for d in at.get('download_button')}
    # The supported --skip-nested training option must not crash any app tab
    # or cause the guide to claim that nested evaluation was completed.
    with tempfile.TemporaryDirectory() as temporary:
        folder=Path(temporary)
        for file in original_hashes:shutil.copy2(RUNTIME/'Models'/file,folder/file)
        debug_meta=dict(meta,nested_binary={},nested_multiclass={})
        (folder/'model_metadata.json').write_text(json.dumps(debug_meta),encoding='utf-8')
        old_directory=os.environ.get('DA06_MODELS_DIR')
        os.environ['DA06_MODELS_DIR']=str(folder)
        try:
            debug_app=AppTest.from_file(str(RUNTIME/'App/app.py'),default_timeout=45).run()
            assert not debug_app.exception
            debug_app.radio(key='nav').set_value('model').run()
            assert not debug_app.exception
            assert any('chưa có nested CV' in message.value for message in debug_app.info)
            assert not any(metric.label=='Nested train CV · Recall' for metric in debug_app.metric)
        finally:
            if old_directory is None:os.environ.pop('DA06_MODELS_DIR',None)
            else:os.environ['DA06_MODELS_DIR']=old_directory
    # One-click sample buttons in the empty result panel: select the preset and predict through the same pipelines
    quick=AppTest.from_file(str(RUNTIME/'App/app.py'),default_timeout=45).run();assert not quick.exception
    quick.radio(key='nav').set_value('predict').run()
    quick.button(key='quick_C').click().run();assert not quick.exception
    q=quick.session_state['last_prediction']
    assert q['profile']=='Hồ sơ C' and quick.session_state['preset']=='Hồ sơ C'
    expected=make_snapshot(dict(PRESETS['Hồ sơ C']),*load_artifacts(),'Hồ sơ C')
    assert q['binary']==expected['binary'] and q['multiclass']==expected['multiclass']
    assert np.allclose(q['multiclass_probability'],expected['multiclass_probability'])
    assert any(d.key=='report_download' for d in quick.get('download_button'))
    passed('Six sidebar pages and three model/data sub-tabs render; result and JSON download persist after CV/data exploration changes; '
           'one-click samples predict like the form and offer the printable report')
    at.radio(key='nav').set_value('model').run()
    for algorithm in ['logistic_regression','gaussian_naive_bayes','knn','decision_tree','svm','random_forest']:
        at.selectbox(key='lesson_algorithm').select(algorithm).run()
        assert not at.exception
    at.selectbox(key='scatter_x').select('AST').run()
    at.selectbox(key='scatter_y').select('AST').run()
    assert not at.exception and any('Chọn hai đặc trưng' in item.value for item in at.info)
    at.selectbox(key='scatter_x').select('ALT').run()
    passed('Six algorithm explanations and interactive scatter controls render without refitting models')
    with tempfile.TemporaryDirectory() as temporary:
        folder=Path(temporary)
        for file in ['model_metadata.json',*original_hashes]:shutil.copy2(RUNTIME/'Models'/file,folder/file)
        old_directory=os.environ.get('DA06_MODELS_DIR')
        os.environ['DA06_MODELS_DIR']=str(folder)
        try:
            warm=AppTest.from_file(str(RUNTIME/'App/app.py'),default_timeout=45).run()
            assert not warm.exception and not warm.error
            artifact=folder/'best_model_binary.pkl';stat=artifact.stat();data=artifact.read_bytes()
            artifact.write_bytes(data[:-1]+bytes([data[-1]^1]))
            os.utime(artifact,ns=(stat.st_atime_ns,stat.st_mtime_ns))
            warm.run()
            assert not warm.exception and any('checksum' in item.value for item in warm.error)
        finally:
            if old_directory is None:os.environ.pop('DA06_MODELS_DIR',None)
            else:os.environ['DA06_MODELS_DIR']=old_directory
    passed('Warm model cache detects changed bytes even when file size and modification time are preserved')
    at.radio(key='nav').set_value('predict').run()
    at.selectbox(key='preset').select('Hồ sơ A').run()
    assert at.session_state['last_prediction']['profile']=='Hồ sơ B'
    at.button[0].click().run();assert at.session_state['last_prediction']['profile']=='Hồ sơ A'
    # The page keeps typed values across sidebar pages by re-assigning st.session_state['in_*'], which AppTest's
    # widget setter does not survive; set the same state keys directly (typing was checked in a real browser).
    at.session_state['in_a_ALT']=''                          # an empty lab field means "not measured"
    at.button[0].click().run();assert at.session_state['last_prediction']['input']['ALT'] is None
    at.session_state['in_a_ALT']='22,5'                      # decimal comma accepted
    at.button[0].click().run();assert at.session_state['last_prediction']['input']['ALT']==22.5
    at.session_state['in_a_ALT']='abc'                       # invalid text is reported and nothing is predicted
    at.button[0].click().run();assert 'last_prediction' not in at.session_state and at.session_state['form_errors']==[('ALT','ALT phải là số.')]
    passed('Saved result is explicitly separate from unsubmitted inputs; empty lab sent as null; decimal comma read; invalid text blocks prediction')
    at.radio(key='nav').set_value('batch').run()
    at.file_uploader(key='batch_upload').set_value(('valid.csv',content,'text/csv')).run()
    assert not at.exception
    at.button(key='batch_predict').click().run()
    assert not at.exception
    pd.testing.assert_frame_equal(at.session_state['batch_result']['data'],out)
    assert any(d.key=='batch_download' for d in at.get('download_button'))
    passed('UI CSV upload, batch inference and downloadable output match core inference')
    at.file_uploader(key='batch_upload').set_value(('HepatitisCdata.csv',source,'text/csv')).run()
    at.button(key='batch_predict').click().run()
    assert not at.exception
    labelled=at.session_state['batch_result']['data']
    assert len(labelled)==615 and list(labelled.columns[:2])==['row_number','source_category']
    pd.testing.assert_frame_equal(labelled.drop(columns='source_category'),prediction_table(X_all,binary,multi,meta))
    assert any('trùng với dữ liệu đã dùng để huấn luyện' in w.value for w in at.warning)
    passed('UI accepts the original data file, predicts all 615 rows and warns that they overlap training data')
    at.file_uploader(key='batch_upload').set_value(('other.csv',frame.iloc[:1].to_csv(index=False).encode(),'text/csv')).run()
    assert not any(d.key=='batch_download' for d in at.get('download_button'))
    at.file_uploader(key='batch_upload').set_value(('invalid.csv',b'Age,Sex\n30,1','text/csv')).run()
    assert not at.exception and len(at.error)>0
    assert not any(d.key=='batch_download' for d in at.get('download_button'))
    passed('Changed or invalid upload never displays stale batch download')
    at.session_state['last_prediction']=dict(saved,artifact_sha256={})
    at.run();assert 'last_prediction' not in at.session_state
    passed('Result from a different artifact fingerprint is invalidated')
    assert original_hashes=={n:hashlib.sha256((RUNTIME/'Models'/n).read_bytes()).hexdigest() for n in original_hashes}
    passed('UI and regression tests leave saved models byte-for-byte unchanged')
    result={'status':'PASS','app_version':APP_VERSION,'run_id':meta['run_id'],'checks':checks,'artifact_sha256':original_hashes,
            'scope':'Software and same-machine UI tests. No retraining or new claim of clinical/model accuracy.'}
    (RUNTIME/'Results/app_upgrade_tests.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print('ALL',len(checks),'UPGRADE CHECKS PASS')


if __name__=='__main__':main()
