"""Custom6Axis: held-out evaluation only. Run beside 03_train_models.py.
Optional: --quick evaluates separately generated smoke-test artifacts.
Never load joblib files from untrusted sources.
"""
from pathlib import Path
import argparse, hashlib, json, time, platform
import numpy as np
import pandas as pd
import sklearn
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
    fbeta_score, roc_auc_score, average_precision_score, confusion_matrix,
    roc_curve, precision_recall_curve, make_scorer)
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

BASE = Path(__file__).resolve().parent
FEATURES = [f"q{i}" for i in range(1,7)] + [
    f"{part}_{axis}" for part in ("ee","j2","j3","j4") for axis in "xyz"]
TARGET = "collision"
NAMES = ["LR","DT","RF"]
SEED = 42

def require(ok, message):
    if not ok:
        raise ValueError(message)

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def probabilities(model, X):
    p = model.predict_proba(X)[:, list(model.classes_).index(1)]
    require(np.isfinite(p).all() and ((p>=0)&(p<=1)).all(), "Invalid probabilities")
    return p

def metrics(y,p,t):
    pred = (p>=t).astype(int)
    tn,fp,fn,tp = confusion_matrix(y,pred,labels=[0,1]).ravel()
    return dict(threshold=t, accuracy=accuracy_score(y,pred),
        precision=precision_score(y,pred,zero_division=0),
        recall=recall_score(y,pred,zero_division=0),
        f1=f1_score(y,pred,zero_division=0),
        f2=fbeta_score(y,pred,beta=2,zero_division=0),
        roc_auc=roc_auc_score(y,p), average_precision=average_precision_score(y,p),
        specificity=tn/(tn+fp), false_negative_rate=fn/(fn+tp),
        false_positive_rate=fp/(tn+fp), tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp))

def audit(base, tr, md, quick):
    m=read_json(tr/"training_manifest.json")
    require(m["features"]==FEATURES and m["target"]==TARGET, "Manifest feature mismatch")
    require(m["quick"]==quick and m["test_evaluated"] is False, "Invalid training manifest")
    require(m["seed"]==SEED and m["selected_model"] in NAMES, "Unexpected training settings")
    require(m["sklearn_version"]==sklearn.__version__, "Use the exact scikit-learn version used in training")
    source=base/"robot_collision_15000.csv"
    require(digest(source)==m["sha256"], "Original dataset SHA-256 mismatch")
    raw=pd.read_csv(source)
    cols=FEATURES+[TARGET]
    require(quick or len(raw)==15000, "Expected 15000 source samples")
    require(np.isfinite(raw[cols].to_numpy(dtype=float)).all() and set(raw[TARGET])=={0,1}, "Invalid source")
    require(not raw[FEATURES].duplicated().any() and not raw[FEATURES[:6]].duplicated().any(), "Duplicate configurations")
    ids=np.arange(len(raw))
    train,rest=train_test_split(ids,test_size=.30,random_state=SEED,stratify=raw[TARGET])
    val,test=train_test_split(rest,test_size=.50,random_state=SEED,stratify=raw[TARGET].iloc[rest])
    expected={"train":train,"validation":val,"test":test}
    require(m["split_sizes"]=={k:len(v) for k,v in expected.items()}, "Split sizes mismatch")
    require(quick or len(test)==2250, "Expected 2250 test rows")
    split=pd.read_csv(tr/"split_indices.csv")
    require(len(split)==len(raw) and np.array_equal(split.row_id,ids), "Invalid split index file")
    parts={}
    for name,indices in expected.items():
        d=pd.read_csv(tr/f"{name}.csv")
        require(list(d.columns)==["row_id"]+cols, f"{name}: column mismatch")
        require(np.array_equal(d.row_id,indices), f"{name}: split membership/order mismatch")
        require(np.array_equal(split.loc[indices,"split"],np.repeat(name,len(indices))), "Split index mismatch")
        require(np.allclose(d[cols].to_numpy(float),raw.iloc[indices][cols].to_numpy(float),rtol=1e-12,atol=1e-12), f"{name}: source values mismatch")
        require(set(d[TARGET])=={0,1}, f"{name}: missing class")
        parts[name]=d
    vm=pd.read_csv(tr/"validation_metrics.csv").set_index("model")
    tc=pd.read_csv(tr/"threshold_comparison.csv")
    require(len(vm)==3 and set(vm.index)==set(NAMES) and len(tc)==6, "Invalid validation records")
    ranked=vm.sort_values(["f2","recall","precision"],ascending=False,kind="stable")
    require(ranked.index[0]==m["selected_model"], "Selected model mismatch")
    models={}; thresholds={}
    for name in NAMES:
        meta=read_json(md/f"{name}_metadata.json")
        t=float(meta["threshold"])
        require(meta["features"]==FEATURES and meta["target"]==TARGET and meta["positive_class"]==1 and meta["model"]==name and meta["quick"]==quick, "Model metadata mismatch")
        require(meta["sklearn_version"]==sklearn.__version__ and meta["decision_rule"]=="collision_probability >= threshold", "Model metadata version/rule mismatch")
        require(0<=t<=1 and t==m["models"][name]["threshold"], "Threshold mismatch")
        require(meta["best_params"]==m["models"][name]["best_params"], "Parameter record mismatch")
        require(np.isclose(vm.loc[name,"threshold"],t,rtol=0,atol=1e-12), "Validation threshold mismatch")
        require(np.isclose(vm.loc[name,"cv_f2"],m["models"][name]["cv_f2"],rtol=0,atol=1e-12), "CV score mismatch")
        model=joblib.load(md/f"{name}.joblib")
        require(list(model.feature_names_in_)==FEATURES and set(model.classes_)=={0,1}, "Loaded model schema mismatch")
        require(all(model.get_params()[k]==v for k,v in meta["best_params"].items()), "Loaded parameters mismatch")
        # Reproduce validation records using frozen models and thresholds only.
        vd=parts["validation"]
        p=probabilities(model,vd[FEATURES])
        for mode,th in [("default",.5),("tuned",t)]:
            record=tc[(tc.model==name)&(tc["mode"]==mode)]
            require(len(record)==1,"Missing/duplicate threshold comparison")
            actual=metrics(vd[TARGET],p,th)
            for k,v in actual.items():
                if k in record.columns:
                    require(np.isclose(record.iloc[0][k],v,rtol=0,atol=1e-9),f"{name}: validation {mode} {k} mismatch")
                if mode=="tuned" and k in vm.columns:
                    require(np.isclose(vm.loc[name,k],v,rtol=0,atol=1e-9),f"{name}: validation summary {k} mismatch")
        models[name]=model; thresholds[name]=t
    return m,parts,models,thresholds

def benchmark(model,X,repeats):
    rows=[]
    for size in [1,len(X)]:
        batch=X.iloc[:size]
        for _ in range(3):
            probabilities(model,batch)
        times=[]
        for _ in range(repeats):
            start=time.perf_counter_ns()
            probabilities(model,batch)
            times.append((time.perf_counter_ns()-start)/1e6)
        rows.append(dict(batch_size=size,repeats=repeats,median_batch_ms=np.median(times),
            p95_batch_ms=np.percentile(times,95),median_ms_per_sample=np.median(times)/size,
            throughput_samples_s=1000*size/np.median(times)))
    return rows

def figures(out, summary, comparison, probs, y, mdi, perm, timing, selected):
    folder=out/"figures"; folder.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size":10,"pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False})
    def save(fig,name):
        fig.tight_layout()
        fig.savefig(folder/(name+".png"),dpi=300,bbox_inches="tight")
        fig.savefig(folder/(name+".pdf"),bbox_inches="tight")
        plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(10,3.5))
    for ax,name in zip(axes,NAMES):
        r=summary.loc[name]; cm=np.array([[r.tn,r.fp],[r.fn,r.tp]],int)
        ax.imshow(cm,cmap="Blues",vmin=0,vmax=len(y))
        for (i,j),v in np.ndenumerate(cm):
            ax.text(j,i,str(v),ha="center",va="center",color="white" if v>len(y)/2 else "black")
        ax.set(xticks=[0,1],yticks=[0,1],xticklabels=["Safe","Collision"],yticklabels=["Safe","Collision"],title=name,xlabel="Predicted",ylabel="Actual")
    fig.suptitle("Test confusion matrices (frozen thresholds)")
    save(fig,"01_confusion_matrices")
    fig,ax=plt.subplots(figsize=(5.5,4.5))
    for n in NAMES:
        fpr,tpr,_=roc_curve(y,probs[n]); ax.plot(fpr,tpr,label=f"{n} (AUC={summary.loc[n,'roc_auc']:.3f})")
    ax.plot([0,1],[0,1],"--",label="Chance"); ax.set(xlabel="False positive rate",ylabel="True positive rate",title="Test ROC curves"); ax.legend()
    save(fig,"02_roc_curves")
    fig,ax=plt.subplots(figsize=(5.5,4.5))
    for n in NAMES:
        p,r,_=precision_recall_curve(y,probs[n]); ax.plot(r,p,label=f"{n} (AP={summary.loc[n,'average_precision']:.3f})")
    ax.axhline(np.mean(y),linestyle="--",label="Prevalence"); ax.set(xlabel="Recall",ylabel="Precision",title="Test precision-recall curves"); ax.legend()
    save(fig,"03_precision_recall_curves")
    def bars(frame,title,ylabel,filename,limit=None):
        ax=frame.plot.bar(figsize=(8,4),rot=0)
        ax.set(title=title,ylabel=ylabel,xlabel="")
        if limit: ax.set_ylim(*limit)
        save(ax.figure,filename)
    bars(summary[["accuracy","precision","recall","f1","f2","roc_auc","average_precision"]].T,"Test performance","Score","04_model_performance",(0,1.05))
    bars(summary[["false_negative_rate","false_positive_rate"]],"Test collision error rates","Rate","05_collision_error_rates",(0,1))
    fig,axes=plt.subplots(1,2,figsize=(8,4))
    for ax,k in zip(axes,["recall","f2"]):
        comparison.pivot(index="model",columns="mode",values=k).reindex(NAMES)[["default","tuned"]].plot.bar(ax=ax,rot=0)
        ax.set(title=k.upper(),ylim=(0,1.05),xlabel="",ylabel="Score")
    fig.suptitle("Test comparison of pre-fixed thresholds")
    save(fig,"06_threshold_comparison")
    fig,ax=plt.subplots(figsize=(6,5))
    s=mdi.sort_values("importance"); ax.barh(s.feature,s.importance)
    ax.set(title="Random forest impurity importance",xlabel="Mean decrease in impurity")
    save(fig,"07_rf_feature_importance")
    fig,ax=plt.subplots(figsize=(6,5))
    s=perm.sort_values("importance_mean"); ax.barh(s.feature,s.importance_mean,xerr=s.importance_std)
    ax.axvline(0,linewidth=.8); ax.set(title=f"{selected} validation permutation importance",xlabel="Decrease in fixed-threshold F2")
    save(fig,"08_permutation_importance")
    fig,axes=plt.subplots(1,2,figsize=(8,4))
    for ax,(size,d) in zip(axes,timing.groupby("batch_size")):
        ax.bar(d.model,d.median_ms_per_sample)
        ax.set(title=f"Batch size {size}",ylabel="Median ms per sample")
    fig.suptitle("Prediction latency (local benchmark)")
    save(fig,"09_inference_time")
    fig,axes=plt.subplots(1,3,figsize=(10,3.4),sharey=True)
    for ax,n in zip(axes,NAMES):
        for label,text in [(0,"Non-collision"),(1,"Collision")]:
            ax.hist(probs[n][np.asarray(y)==label],bins=np.linspace(0,1,26),density=True,histtype="step",label=text)
        ax.axvline(summary.loc[n,"threshold"],linestyle="--",label="Frozen threshold")
        ax.set(title=n,xlabel="Collision score",ylabel="Density"); ax.legend(fontsize=7)
    save(fig,"10_collision_score_distribution")

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base",type=Path,default=BASE)
    parser.add_argument("--quick",action="store_true")
    args=parser.parse_args()
    base=args.base.resolve(); tag="_quick" if args.quick else ""
    tr=base/"results"/("training"+tag); md=base/"models"/("collision"+tag)
    out=base/"results"/("evaluation"+tag)
    print("Auditing saved training artifacts...",flush=True)
    m,parts,models,thresholds=audit(base,tr,md,args.quick)
    out.mkdir(parents=True,exist_ok=True)
    (out/"evaluation_manifest.json").unlink(missing_ok=True)
    test=parts["test"]; X=test[FEATURES]; y=test[TARGET]
    preds=test[["row_id",TARGET]].copy()
    rows=[]; comparisons=[]; timings=[]; probs={}; roc_rows=[]; pr_rows=[]
    for n in NAMES:
        print(f"Evaluating {n} on held-out set...",flush=True)
        p=probabilities(models[n],X); probs[n]=p
        for mode,t in [("default",.5),("tuned",thresholds[n])]:
            r=metrics(y,p,t); comparisons.append(dict(model=n,mode=mode,**r))
            preds[f"{n}_{mode}_prediction"]=(p>=t).astype(int)
            if mode=="tuned": rows.append(dict(model=n,**r))
        preds[f"{n}_probability"]=p
        timings.extend(dict(model=n,**r) for r in benchmark(models[n],X,10 if args.quick else 30))
        fpr,tpr,t=roc_curve(y,p)
        roc_rows.extend(dict(model=n,fpr=a,tpr=b,threshold=c) for a,b,c in zip(fpr,tpr,t))
        prec,rec,t=precision_recall_curve(y,p)
        pr_rows.extend(dict(model=n,precision=a,recall=b,threshold=c) for a,b,c in zip(prec,rec,np.r_[t,np.nan]))
    summary=pd.DataFrame(rows).set_index("model")
    comparison=pd.DataFrame(comparisons)
    timing=pd.DataFrame(timings)
    mdi=pd.DataFrame({"feature":FEATURES,"importance":models["RF"].feature_importances_})
    selected=m["selected_model"]; vd=parts["validation"]
    # Diagnostic only, on validation, to avoid using the test set for feature selection.
    def fixed_f2(est,Xp,yp):
        return fbeta_score(yp,probabilities(est,Xp)>=thresholds[selected],beta=2,zero_division=0)
    print("Computing validation permutation importance...",flush=True)
    pi=permutation_importance(models[selected],vd[FEATURES],vd[TARGET],scoring=fixed_f2,
        n_repeats=3 if args.quick else 10,random_state=SEED,n_jobs=1)
    perm=pd.DataFrame({"feature":FEATURES,"importance_mean":pi.importances_mean,"importance_std":pi.importances_std})
    perm_raw=pd.DataFrame(pi.importances,index=FEATURES).rename_axis("feature")
    summary.to_csv(out/"test_metrics.csv")
    comparison.to_csv(out/"threshold_comparison.csv",index=False)
    comparison[["model","mode","threshold","tn","fp","fn","tp"]].to_csv(out/"confusion_matrices.csv",index=False)
    preds.to_csv(out/"test_predictions.csv",index=False)
    mdi.to_csv(out/"feature_importance.csv",index=False)
    perm.assign(model=selected,dataset="validation").to_csv(out/"permutation_importance.csv",index=False)
    perm_raw.to_csv(out/"permutation_importance_repeats.csv")
    timing.to_csv(out/"inference_time.csv",index=False)
    pd.DataFrame(roc_rows).to_csv(out/"roc_curve_points.csv",index=False)
    pd.DataFrame(pr_rows).to_csv(out/"pr_curve_points.csv",index=False)
    pd.read_csv(tr/"validation_metrics.csv").to_csv(out/"validation_metrics_reference.csv",index=False)
    pd.read_csv(tr/"threshold_comparison.csv").to_csv(out/"validation_threshold_reference.csv",index=False)
    audit_report={"status":"passed","source_sha256":m["sha256"],"split_sizes":m["split_sizes"],
        "checks":["source hash","exact split reconstruction","partition contents","duplicate joint configurations",
        "feature allowlist excludes min_distance","model metadata/parameters/version","reproduced validation metrics"],
        "limitations":"Cannot prove model fitting provenance or detect near-duplicates, environment shift or all semantic leakage."}
    (out/"data_leakage_audit.json").write_text(json.dumps(audit_report,indent=2),encoding="utf-8")
    figures(out,summary,comparison,probs,y,mdi,perm,timing,selected)
    info={"status":"complete","quick":args.quick,"selected_model_from_validation":selected,
        "test_samples":len(y),"thresholds":thresholds,"source_sha256":m["sha256"],
        "training_manifest_sha256":digest(tr/"training_manifest.json"),
        "model_sha256":{n:digest(md/f"{n}.joblib") for n in NAMES},
        "sklearn_version":sklearn.__version__,"python":platform.python_version(),"platform":platform.platform(),
        "permutation_dataset":"validation","permutation_repeats":3 if args.quick else 10,
        "timing_scope":"predict_proba plus probability extraction/validation; excludes feature construction, model loading and MATLAB IPC",
        "test_used_for_selection":False,"retrained":False}
    (out/"evaluation_summary.txt").write_text(
        "Held-out test results (frozen validation thresholds)\n"+summary.to_string()+
        "\n\nSelected model (unchanged): "+selected+
        "\nPermutation importance: validation set only. Scores are not calibrated physical risks.\n"
        "Geometric collision checks remain required. Same-environment test only.\n",encoding="utf-8")
    (out/"evaluation_manifest.json").write_text(json.dumps(info,indent=2),encoding="utf-8")
    print(summary[["accuracy","precision","recall","f1","f2","roc_auc","average_precision","false_negative_rate"]].to_string())
    print("Selected model (unchanged):",selected)
    print("Evaluation completed successfully.")
    print("Output:",out)

if __name__=="__main__":
    main()
