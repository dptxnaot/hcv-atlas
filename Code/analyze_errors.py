"""Post-selection diagnostic analysis; never changes selected models or test split.

Permutation importance refits the frozen selected binary configuration in five TRAIN
folds and permutes validation inputs. This is not nested model selection and cannot
undo prior data exploration. Error profiles describe the previously viewed test.
Bootstrap intervals resample the saved test predictions; they describe uncertainty only.
"""
import hashlib, json, warnings, argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import make_scorer, fbeta_score, f1_score, brier_score_loss
from sklearn.calibration import calibration_curve
from threadpoolctl import threadpool_limits
from project_core import RUNTIME, FEATURES, CLASS_NAMES, load_dataset, load_artifacts, classifier_parts
from study_validation import load_verified_study, verify_prediction_table

warnings.filterwarnings('ignore',message=r'.*probability.*deprecated.*',category=FutureWarning,module=r'sklearn\.svm\._base')
BOOTSTRAP_RESAMPLES=2000

def bootstrap_test_ci(tables,resamples=BOOTSTRAP_RESAMPLES,seed=42):
    """Percentile bootstrap 95% CI of fixed-test scores (Efron & Tibshirani 1993).

    Rows of the saved, model-verified prediction tables are drawn with replacement; nothing is
    refitted or predicted again. Labels stay fixed (0/1; all five classes) with zero_division=0,
    the definitions of train_models.py, so a class absent from a resample counts as F1 = 0.
    """
    metrics={'binary':{'f1':lambda t,p:f1_score(t,p,zero_division=0),
                       'f2':lambda t,p:fbeta_score(t,p,beta=2,zero_division=0)},
             'multiclass':{'macro_f1':lambda t,p:f1_score(t,p,labels=list(range(len(CLASS_NAMES))),
                                                          average='macro',zero_division=0)}}
    result={}
    for task,scores in metrics.items():
        t=tables[task].y_true.to_numpy(dtype=int);p=tables[task].y_pred.to_numpy(dtype=int)
        draws=np.random.default_rng(seed).integers(0,len(t),size=(resamples,len(t)))
        result[task]={'n_test_rows':len(t)}
        for name,score in scores.items():
            values=np.array([score(t[i],p[i]) for i in draws])
            low,high=np.percentile(values,[2.5,97.5])
            result[task][name]={'test':float(score(t,p)),'ci95_percentile':[float(low),float(high)],
                'bootstrap_mean':float(values.mean()),'bootstrap_std':float(values.std(ddof=1))}
    return result

CALIBRATION_BINS=10

def reliability(y_true,prob,bins=CALIBRATION_BINS):
    """Uniform-width bins: mean predicted probability vs observed frequency, with counts and ECE."""
    edges=np.linspace(0,1,bins+1);which=np.clip(np.digitize(prob,edges[1:-1]),0,bins-1)
    rows=[];ece=0.0
    for b in range(bins):
        mask=which==b
        if not mask.any():continue
        mean_p=float(prob[mask].mean());observed=float(y_true[mask].mean())
        rows.append({'bin':[float(edges[b]),float(edges[b+1])],'n':int(mask.sum()),'mean_predicted':mean_p,'observed':observed})
        ece+=mask.mean()*abs(mean_p-observed)
    return rows,float(ece)

def oof_calibration(binary,multi,X,y,ym,splits,cv):
    """Out-of-fold probabilities of the frozen deployed configurations on TRAIN only (test never touched)."""
    out={};curves={}
    for task,artifact,target,key in [('binary',binary,y,'binary_train'),('multiclass',multi,ym,'multiclass_train')]:
        train=np.asarray(splits[key]);test=set(splits[key.replace('train','test')])
        labels=target.iloc[train].to_numpy();n_classes=2 if task=='binary' else 5
        oof=np.full((len(train),n_classes),np.nan)
        for a,b in cv.split(X.iloc[train],labels):
            assert not set(train[a])&set(train[b]) and not set(train[b])&test
            pipe=clone(artifact['pipeline']).fit(X.iloc[train[a]],labels[a])
            oof[b]=pipe.predict_proba(X.iloc[train[b]])
        assert np.isfinite(oof).all()
        onehot=np.eye(n_classes)[labels]
        if task=='binary':
            prob=oof[:,1];truth=labels.astype(float)
            rows,ece=reliability(truth,prob)
            curves[task]=(prob,truth)
            out[task]={'n':len(train),'positives':int(labels.sum()),'brier':float(brier_score_loss(labels,prob)),
                       'brier_always_prevalence':float(brier_score_loss(labels,np.full(len(labels),labels.mean()))),
                       'ece':ece,'bins':rows,'probability_of':'class 1 (Other categories)'}
        else:
            confidence=oof.max(axis=1);correct=(oof.argmax(axis=1)==labels).astype(float)
            rows,ece=reliability(correct,confidence)
            curves[task]=(confidence,correct)
            out[task]={'n':len(train),'brier_multiclass':float(((oof-onehot)**2).sum(axis=1).mean()),
                       'top_label_accuracy':float(correct.mean()),'mean_top_label_confidence':float(confidence.mean()),
                       'ece_top_label':ece,'bins':rows,'probability_of':'top-label confidence vs accuracy'}
    return out,curves

def plot_calibration(curves,path):
    fig,axes=plt.subplots(1,2,figsize=(11,4.6))
    titles={'binary':'Nhị phân: SVM đã hiệu chuẩn, P(lớp 1)','multiclass':'Năm lớp: Random Forest, nhãn dự đoán'}
    labels={'binary':('Xác suất dự đoán trung bình','Tỉ lệ thực tế thuộc lớp 1'),
            'multiclass':('Độ tin cậy trung bình của nhãn dự đoán','Tỉ lệ dự đoán đúng')}
    for ax,(task,(prob,truth)) in zip(axes,curves.items()):
        rows,_=reliability(truth,prob)
        ax.plot([0,1],[0,1],'--',color='#9AA5B1',linewidth=1,label='Hiệu chuẩn hoàn hảo')
        ax.plot([r['mean_predicted'] for r in rows],[r['observed'] for r in rows],'o-',color='#285F80',label='Ngoài phần, tập huấn luyện')
        for r in rows:ax.annotate(str(r['n']),(r['mean_predicted'],r['observed']),textcoords='offset points',xytext=(4,-11),fontsize=8,color='#384657')
        ax.set_xlim(0,1);ax.set_ylim(0,1.02);ax.set_xlabel(labels[task][0]);ax.set_ylabel(labels[task][1])
        ax.set_title(titles[task],fontsize=11);ax.legend(loc='upper left',fontsize=9);ax.grid(alpha=.25)
    fig.text(.5,.005,'10 khoảng đều; số cạnh điểm là số hồ sơ trong khoảng; xác suất ngoài phần, 5 phần trên 492 dòng huấn luyện (không dùng tập kiểm tra).',ha='center',fontsize=8.5,color='#384657')
    fig.tight_layout(rect=(0,.04,1,1));fig.savefig(path,dpi=180);plt.close(fig)

def verify_source():
    """Optional online source check; read ZIP in memory, never replace local CSV."""
    import urllib.request,zipfile,io
    url='https://archive.ics.uci.edu/static/public/571/hcv+data.zip'
    data=urllib.request.urlopen(url,timeout=30).read()
    archive=zipfile.ZipFile(io.BytesIO(data))
    name=next(n for n in archive.namelist() if n.endswith('.csv'))
    official_bytes=archive.read(name)
    local_path=RUNTIME/'Data/HepatitisCdata.csv'
    official=pd.read_csv(io.BytesIO(official_bytes));local=pd.read_csv(local_path)
    pd.testing.assert_frame_equal(local,official,check_exact=True)
    result={'status':'PASS','source_url':url,'source_file':name,'csv_shape':list(local.shape),
        'local_sha256':hashlib.sha256(local_path.read_bytes()).hexdigest(),
        'official_csv_sha256':hashlib.sha256(official_bytes).hexdigest(),
        'comparison':'Parsed rows, columns, values, dtypes and missingness equal with check_exact=True',
        'teacher_suggested_url':'https://www.kaggle.com/datasets/fedesoriano/hepatitis-c-dataset',
        'kaggle_file_bytes_verified':False}
    result['uci_bytes_equal']=result['local_sha256']==result['official_csv_sha256']
    (RUNTIME/'Results/data_provenance_check.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print('PASS exact official UCI comparison; UCI CSV byte equality:',result['uci_bytes_equal'])

def main():
    binary,multi,meta=load_artifacts()
    raw,X,y,ym,splits=load_verified_study(meta)
    models=RUNTIME/'Models'
    hashes={n:hashlib.sha256((models/n).read_bytes()).hexdigest() for n in ['best_model_binary.pkl','best_model_multiclass.pkl']}
    ti=np.asarray(splits['binary_train']);te=set(splits['binary_test'])
    rows=[];tables={}
    for task,artifact,target,train_key in [('binary',binary,y,'binary_train'),('multiclass',multi,ym,'multiclass_train')]:
        pred=pd.read_csv(RUNTIME/'Results'/f'{task}_test_predictions.csv')
        verify_prediction_table(task,pred,X,target,splits[f'{task}_test'],artifact['pipeline'])
        tables[task]=pred
        indices=pred.source_index.to_numpy(dtype=int)
        pipe=artifact['pipeline']
        np.testing.assert_array_equal(pred.y_true,target.iloc[indices])
        np.testing.assert_array_equal(pred.y_pred,pipe.predict(X.iloc[indices]))
        train=np.asarray(splits[train_key]);train_x=X.iloc[train]
        for _,row in pred[pred.y_true!=pred.y_pred].iterrows():
            idx=int(row.source_index);record={'task':task,'source_index':idx,'csv_id':int(raw.iloc[idx]['Unnamed: 0']),
                'category':raw.iloc[idx].Category,'y_true':int(row.y_true),'y_pred':int(row.y_pred),
                'true_name':('Blood Donor' if int(row.y_true)==0 else 'Other categories') if task=='binary' else CLASS_NAMES[int(row.y_true)],
                'predicted_name':('Blood Donor' if int(row.y_pred)==0 else 'Other categories') if task=='binary' else CLASS_NAMES[int(row.y_pred)],
                'input':{f:None if pd.isna(X.iloc[idx][f]) else float(X.iloc[idx][f]) for f in FEATURES},
                'missing_features':[f for f in FEATURES if pd.isna(X.iloc[idx][f])],
                'train_empirical_percentile':{f:None if pd.isna(X.iloc[idx][f]) else float((train_x[f].dropna()<=X.iloc[idx][f]).mean()) for f in FEATURES}}
            probabilities=pipe.predict_proba(X.iloc[[idx]])[0]
            record['probabilities']=probabilities.tolist()
            if task=='binary':
                threshold=classifier_parts(pipe)['threshold']
                record['decision_threshold']=threshold
                record['probability_minus_threshold']=None if threshold is None else float(probabilities[1]-threshold)
                # Descriptive neighbours in the already-fitted pipeline's input space.
                tr=pipe[:-1].transform(train_x);point=pipe[:-1].transform(X.iloc[[idx]])[0]
                distances=np.linalg.norm(tr-point,axis=1);nearest=np.argsort(distances)[:5]
                scaled=not isinstance(pipe.named_steps.get('scaler','passthrough'),str)
                record['neighbor_distance_space']='train-fitted transformed features (scaler step)' if scaled else 'imputed features in recorded units'
                record['nearest_train']=[{'source_index':int(train[j]),'binary_label':int(y.iloc[train[j]]),
                    'distance':float(distances[j]),**({'distance_scaled':float(distances[j])} if scaled else {})} for j in nearest]
            rows.append(record)
    ci=bootstrap_test_ci(tables)
    np.testing.assert_allclose([ci['binary']['f1']['test'],ci['binary']['f2']['test'],ci['multiclass']['macro_f1']['test']],
        [meta['metrics_test']['f1'],meta['metrics_test']['f2'],meta['multiclass_metrics']['macro_f1']],rtol=0,atol=1e-12)
    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
    importance_rows=[];folds=[]
    scorer=make_scorer(fbeta_score,beta=2,zero_division=0)
    with threadpool_limits(limits=1):
        for fold,(a,b) in enumerate(cv.split(X.iloc[ti],y.iloc[ti]),1):
            train_idx=ti[a];validation_idx=ti[b]
            assert not set(train_idx)&set(validation_idx)
            assert not set(train_idx)&te and not set(validation_idx)&te
            pipe=clone(binary['pipeline']).fit(X.iloc[train_idx],y.iloc[train_idx])
            pi=permutation_importance(pipe,X.iloc[validation_idx],y.iloc[validation_idx],scoring=scorer,
                n_repeats=10,random_state=420+fold,n_jobs=1)
            baseline=float(scorer(pipe,X.iloc[validation_idx],y.iloc[validation_idx]))
            folds.append({'fold':fold,'train_indices':train_idx.tolist(),'validation_indices':validation_idx.tolist(),
                'validation_f2':baseline})
            for j,f in enumerate(FEATURES):
                for repeat,value in enumerate(pi.importances[j],1):
                    importance_rows.append({'fold':fold,'repeat':repeat,'feature':f,'f2_drop':float(value)})
        calibration,curves=oof_calibration(binary,multi,X,y,ym,splits,cv)
    plot_calibration(curves,RUNTIME/'Figures/calibration_oof.png')
    frame=pd.DataFrame(importance_rows)
    frame.to_csv(RUNTIME/'Results/binary_permutation_cv.csv',index=False)
    is_svm=classifier_parts(binary['pipeline'])['base'].__class__.__name__=='SVC'
    if is_svm:frame.to_csv(RUNTIME/'Results/svm_permutation_cv.csv',index=False)
    summary=frame.groupby('feature').f2_drop.agg(['mean','std']).sort_values('mean',ascending=False)
    fig,ax=plt.subplots(figsize=(8,5.5));plot=summary.iloc[::-1]
    ax.barh(plot.index,plot['mean'],xerr=plot['std'],color='#285F80',capsize=2)
    ax.axvline(0,color='black',linewidth=.8)
    ax.set_xlabel(f'F2 drop: fixed selected {meta["best_binary_model"]}, TRAIN CV validation')
    ax.set_title('Diagnostic importance; 5 folds × 10 repeats; error bars are std')
    fig.tight_layout();fig.savefig(RUNTIME/'Figures/binary_permutation_cv.png',dpi=180)
    if is_svm:fig.savefig(RUNTIME/'Figures/svm_permutation_cv.png',dpi=180)
    plt.close(fig)
    result={'run_id':meta['run_id'],'artifact_sha256':hashes,'error_cases':rows,
        'descriptive_group_statistics':[{'feature':f,**{str(g):{
            'n':int(X.loc[y==g,f].count()),'median':float(X.loc[y==g,f].median()),
            'q1':float(X.loc[y==g,f].quantile(.25)),'q3':float(X.loc[y==g,f].quantile(.75))} for g in [0,1]}}
            for f in ['ALB','ALT','AST','BIL','CHE','GGT']],
        'error_count':{'binary':sum(r['task']=='binary' for r in rows),'multiclass':sum(r['task']=='multiclass' for r in rows)},
        'selected_model_permutation':{'model':meta['best_binary_model'],'scoring':'F2','folds':folds,'repeats':10,'seed':42,
            'summary':[{'feature':f,'mean_f2_drop':float(r['mean']),'std_f2_drop':float(r['std'])} for f,r in summary.iterrows()],
            'scope':'Frozen selected configuration refitted in train-only CV; descriptive post-selection diagnostics, not nested or external evaluation. Correlated features and small folds limit interpretation; no causal or clinical importance claim.'},
        'test_bootstrap_ci':{'method':'Percentile bootstrap; rows of each saved test prediction table drawn with replacement',
            'resamples':BOOTSTRAP_RESAMPLES,'seed':42,**ci,
            'scope':'Sampling uncertainty of the previously viewed fixed test only; no model, threshold or selection uses it.'},
        'oof_calibration':{**calibration,'cv':'StratifiedKFold 5, shuffle, seed 42, train rows only','bins':CALIBRATION_BINS,
            'scope':'Post-selection check of the frozen deployed configurations; not nested, does not change any model or threshold.'},
        'scope':'Error cases are descriptive analysis of previously viewed fixed test; no model or threshold chosen using these cases.'}
    if is_svm:result['svm_permutation']=result['selected_model_permutation']
    result['source_sha256']={name:hashlib.sha256((RUNTIME/name).read_bytes()).hexdigest() for name in
        ['Data/HepatitisCdata.csv','Results/split_indices.json','Results/binary_test_predictions.csv',
         'Results/multiclass_test_predictions.csv','Code/analyze_errors.py','Code/study_validation.py']}
    (RUNTIME/'Results/interpretability_and_errors.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    assert hashes=={n:hashlib.sha256((models/n).read_bytes()).hexdigest() for n in hashes}
    print(f'PASS unchanged model hashes; binary errors {result["error_count"]["binary"]}; '
          f'multi errors {result["error_count"]["multiclass"]}; train-only permutation folds disjoint from test')
    for task,name in [('binary','f1'),('binary','f2'),('multiclass','macro_f1')]:
        entry=ci[task][name]
        print(f'Bootstrap {BOOTSTRAP_RESAMPLES} test {task} {name}: {entry["test"]:.4f}, 95% CI '
              f'[{entry["ci95_percentile"][0]:.4f}, {entry["ci95_percentile"][1]:.4f}]')
    print(f"OOF calibration (train): binary Brier {calibration['binary']['brier']:.4f}, ECE {calibration['binary']['ece']:.4f}; "
          f"multiclass Brier {calibration['multiclass']['brier_multiclass']:.4f}, top-label ECE {calibration['multiclass']['ece_top_label']:.4f}")
    print(summary.to_string())

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--verify-source',action='store_true',help='Online UCI exact-value verification; does not replace local data')
    parser.add_argument('--source-only',action='store_true',help='Only verify source, without repeating diagnostics')
    args=parser.parse_args()
    if args.verify_source or args.source_only:verify_source()
    if not args.source_only:main()
