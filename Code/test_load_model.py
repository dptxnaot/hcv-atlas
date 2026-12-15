"""Contract tests, metadata consistency, persistence and Streamlit interaction."""
import json, os, sys, tempfile, shutil
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, recall_score, f1_score, roc_auc_score
from project_core import RUNTIME, FEATURES, PRESETS, load_artifacts, predict_records, validate_input, load_dataset


def main():
    if hasattr(sys.stdout,'reconfigure'): sys.stdout.reconfigure(encoding='utf-8')
    binary,multi,meta=load_artifacts()
    passed=[]; demos=[]
    for name, record in PRESETS.items():
        frame=pd.DataFrame([record]);pred=predict_records(frame,binary,multi)
        for key in ['binary_probability','multiclass_probability']:
            a=pred[key]; assert np.isfinite(a).all() and ((a>=0)&(a<=1)).all();np.testing.assert_allclose(a.sum(axis=1),1)
        reversed_frame=frame[list(reversed(FEATURES))]
        pred2=predict_records(reversed_frame,binary,multi)
        np.testing.assert_allclose(pred['binary_probability'],pred2['binary_probability'])
        missing=frame.copy();missing.loc[0,'ALT']=np.nan;predict_records(missing,binary,multi)
        demos.append({'profile':name,'input':record,'binary':int(pred['binary'][0]),'multiclass':int(pred['multiclass'][0]),
                      'binary_probability':pred['binary_probability'][0].tolist(),'multiclass_probability':pred['multiclass_probability'][0].tolist(),
                      'disagreement':bool(pred['binary'][0] != int(pred['multiclass'][0]!=0))})
    passed.append('Presets, finite probabilities, sum=1, shuffled column order and missing lab values')
    frame=pd.DataFrame([PRESETS['Hồ sơ A']])
    invalid=[frame.drop(columns=['AST']),frame.assign(extra=1),frame.assign(Sex=.4),frame.assign(AST=-1),
        frame.assign(AST=np.inf),frame.assign(Age=np.nan),frame.assign(Age=0),frame.assign(Age=121),
        frame.assign(GGT='not numeric'),pd.DataFrame(columns=FEATURES)]
    for bad in invalid:
        try:validate_input(bad)
        except (ValueError,TypeError):pass
        else:raise AssertionError('Invalid input was accepted')
    passed.append('Missing/extra columns, invalid Sex, negative/infinite labs, missing Age rejected')
    try:load_artifacts(RUNTIME/'Models'/'nonexistent_test_directory')
    except FileNotFoundError:pass
    else:raise AssertionError('Missing models were not rejected')
    passed.append('Missing artifact directory rejected')
    with tempfile.TemporaryDirectory() as temp:
        folder=Path(temp)
        for name in ['best_model_binary.pkl','best_model_multiclass.pkl','model_metadata.json']:
            shutil.copy2(RUNTIME/'Models'/name,folder/name)
        data=(folder/'best_model_binary.pkl').read_bytes()
        (folder/'best_model_binary.pkl').write_bytes(data[:-1]+bytes([data[-1]^1]))
        try:load_artifacts(folder)
        except ValueError as exc:assert 'checksum' in str(exc)
        else:raise AssertionError('Modified model was accepted')
        (folder/'best_model_binary.pkl').write_bytes(data)
        wrong=dict(meta);wrong['multiclass_mapping']=dict(meta['multiclass_mapping']);wrong['multiclass_mapping']['1=Hepatitis']=1
        (folder/'model_metadata.json').write_text(json.dumps(wrong),encoding='utf-8')
        try:load_artifacts(folder)
        except ValueError as exc:assert 'mapping' in str(exc)
        else:raise AssertionError('Incorrect category mapping was accepted')
    passed.append('Modified model rejected by checksum before deserialization')
    from project_core import check_versions, runtime_versions
    assert meta['runtime_version_warnings']==check_versions(meta['versions'])
    found=runtime_versions()
    with tempfile.TemporaryDirectory() as temp:
        folder=Path(temp)
        for name in ['best_model_binary.pkl','best_model_multiclass.pkl','model_metadata.json']:
            shutil.copy2(RUNTIME/'Models'/name,folder/name)
        original_text=(folder/'model_metadata.json').read_text(encoding='utf-8')
        major,minor_part,*_=found['scikit-learn'].split('.')
        for name,saved,blocked in [('scikit-learn',f'{major}.{int(minor_part)+1}.0',True),('python','2.7.18',True),
                                   ('scikit-learn',f'{major}.{minor_part}.999',False),('numpy','0.1.0',False)]:
            changed=json.loads(original_text);changed['versions']=dict(changed['versions']);changed['versions'][name]=saved
            (folder/'model_metadata.json').write_text(json.dumps(changed),encoding='utf-8')
            if blocked:
                try:load_artifacts(folder)
                except ValueError as exc:assert 'version' in str(exc)
                else:raise AssertionError(f'{name} {saved} was not blocked')
            else:
                warned=load_artifacts(folder)[2]['runtime_version_warnings']
                assert any(m.startswith(name+' '+saved) for m in warned),warned
    passed.append('Python/scikit-learn minor mismatch blocked before deserialization; patch or other-library mismatch warned')
    from train_models import training_reference
    original=json.loads((RUNTIME/'Results/previous_metadata_reference.json').read_text(encoding='utf-8'))
    with tempfile.TemporaryDirectory() as temp:
        folder=Path(temp);old_path=folder/'model_metadata.json'
        old_path.write_text(json.dumps(original),encoding='utf-8')
        assert training_reference(folder,old_path)==original
        old_path.write_text(json.dumps(meta),encoding='utf-8')
        assert training_reference(folder,old_path)==original
        assert json.loads((folder/'previous_metadata_reference.json').read_text(encoding='utf-8'))==original
    passed.append('Historical comparison preserved after repeated training metadata updates')
    raw,X,y,ym=load_dataset();split=json.loads((RUNTIME/'Results/split_indices.json').read_text(encoding='utf-8'))
    for train_key,test_key in [('binary_train','binary_test'),('multiclass_train','multiclass_test')]:
        assert not set(split[train_key]) & set(split[test_key]);assert len(set(split[train_key])|set(split[test_key]))==len(raw)
    idx=split['binary_test'];pred=binary['pipeline'].predict(X.iloc[idx]);prob=binary['pipeline'].predict_proba(X.iloc[idx])[:,1]
    for name,value in [('accuracy',accuracy_score(y.iloc[idx],pred)),('recall',recall_score(y.iloc[idx],pred)),('f1',f1_score(y.iloc[idx],pred)),('roc_auc',roc_auc_score(y.iloc[idx],prob))]:
        np.testing.assert_allclose(value,meta['metrics_test'][name])
    idx=split['multiclass_test'];pred=multi['pipeline'].predict(X.iloc[idx]);np.testing.assert_allclose(f1_score(ym.iloc[idx],pred,average='macro',labels=list(range(5))),meta['multiclass_metrics']['macro_f1'])
    passed.append('Train/test disjoint, all indices accounted for, serialized model metrics match metadata')
    from streamlit.testing.v1 import AppTest
    app_path=RUNTIME/'App/app.py'
    at=AppTest.from_file(str(app_path),default_timeout=30).run()
    assert not at.exception
    at.radio(key='nav').set_value('predict').run();assert not at.exception
    at.button[0].click().run();assert not at.exception and 'last_prediction' in at.session_state
    for name in PRESETS:
        at.selectbox(key='preset').select(name).run();at.button[0].click().run();assert not at.exception
    passed.append('Streamlit initial render, submit and all preset switches')
    at.session_state['in_c_ALT']='';at.button[0].click().run()   # empty field = missing lab (state key, see test_app_workbench)
    assert not at.exception and at.session_state['last_prediction']['input']['ALT'] is None
    passed.append('Streamlit missing-lab submission')
    # Real model outputs can disagree; this is a functional test, not a new accuracy estimate.
    disagree=(binary['pipeline'].predict(X)!=(multi['pipeline'].predict(X)!=0).astype(int))&X.notna().all(axis=1).to_numpy()
    candidates=np.flatnonzero(disagree);assert len(candidates)>0
    case_index=int(candidates[0]);case=X.iloc[case_index]
    at.selectbox(key='preset').select('Tự nhập').run()
    at.session_state['in_custom_Sex']='Nam' if int(case.Sex) else 'Nữ'
    for feature in FEATURES:
        if feature!='Sex':at.session_state['in_custom_'+feature]=str(int(case[feature])) if feature=='Age' else repr(float(case[feature]))
    at.button[0].click().run();assert not at.exception
    # 15/12: bỏ hộp cảnh báo vàng; bất đồng hiện bằng nhãn trên dải tóm tắt kết quả
    assert at.session_state['last_prediction']['disagreement'] and not any('không thống nhất' in w.value for w in at.warning)
    assert any('class="summary"' in e.proto.body and 'Hai mô hình bất đồng' in e.proto.body for e in at.get('html'))
    passed.append('Streamlit real binary/multiclass disagreement tag displayed')
    old_env=os.environ.get('DA06_MODELS_DIR');os.environ['DA06_MODELS_DIR']=str(RUNTIME/'Models/nonexistent_test_directory')
    try:
        bad=AppTest.from_file(str(app_path),default_timeout=30).run();assert not bad.exception and len(bad.error)>0
    finally:
        if old_env is None:os.environ.pop('DA06_MODELS_DIR',None)
        else:os.environ['DA06_MODELS_DIR']=old_env
    passed.append('Streamlit missing-model error stops inference without crash')
    result={'run_id':meta['run_id'],'artifact_sha256':meta.get('artifact_sha256',{}),'status':'PASS','checks':passed,'demo_profiles':demos,
            'ui_disagreement_case':{'source_index':case_index,'input':case.to_dict(),'scope':'UI functional test only; not held-out model evaluation'},
            'scope':'Software and numerical consistency checks, not clinical validation; no verified patient labels for presets.'}
    (RUNTIME/'Results/test_results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    for message in passed:print('PASS',message)
    print('All checks passed; saved Results/test_results.json')


if __name__=='__main__':main()
