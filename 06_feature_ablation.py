"""Custom6Axis RF feature ablation, training/validation only.
Place beside 03_train_models.py. Run without arguments for the real experiment.
--quick uses separate smoke-test directories created by 03 --quick.
No test.csv, test predictions, or formal joblib models are read or modified.
"""
from pathlib import Path
import argparse, hashlib, json, platform, time
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
    f1_score, fbeta_score, roc_auc_score, average_precision_score,
    confusion_matrix, roc_curve, precision_recall_curve)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
FEATURES = [f"q{i}" for i in range(1,7)] + [
    f"{part}_{axis}" for part in ("ee","j2","j3","j4") for axis in "xyz"]
TARGET = "collision"
GROUPS = {"6D":FEATURES[:6], "9D":FEATURES[:9], "18D":FEATURES}
SEED = 42

def require(ok, message):
    if not ok:
        raise ValueError(message)

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def audit(base, quick):
    tag = "_quick" if quick else ""
    tr = base/"results"/("training"+tag)
    m = read_json(tr/"training_manifest.json")
    require(m["features"]==FEATURES and m["target"]==TARGET, "Feature schema mismatch")
    require(m["quick"]==quick and m["seed"]==SEED, "Training mode or seed mismatch")
    require(m["sklearn_version"]==sklearn.__version__, "Use original training scikit-learn version")
    require(m["test_evaluated"] is False, "Unexpected stage-03 manifest")
    sizes=m["split_sizes"]
    require(quick or sizes=={"train":10500,"validation":2250,"test":2250}, "Unexpected split sizes")
    # Read only membership metadata for all partitions, never held-out feature/label values.
    idx=pd.read_csv(tr/"split_indices.csv")
    n=sum(sizes.values())
    require(list(idx.columns)==["row_id","split"] and len(idx)==n and
        np.array_equal(idx.row_id,np.arange(n)), "Invalid split indices")
    require(idx.split.value_counts().to_dict()==sizes, "Split counts mismatch")
    parts={}
    for name in ("train","validation"):
        d=pd.read_csv(tr/f"{name}.csv")
        require(list(d.columns)==["row_id"]+FEATURES+[TARGET], f"{name}: schema mismatch")
        require(len(d)==sizes[name] and d.row_id.is_unique and
            set(d.row_id)==set(idx.loc[idx.split==name,"row_id"]), f"{name}: membership mismatch")
        require(np.isfinite(d[FEATURES+[TARGET]].to_numpy(float)).all() and
            set(d[TARGET])=={0,1}, f"{name}: invalid data")
        parts[name]=d
    both=pd.concat(parts.values(),ignore_index=True)
    require(both.row_id.is_unique and not both[FEATURES[:6]].duplicated().any(),
        "Overlapping or duplicate configurations in development partitions")
    # Match stage 03's float parsing: source was read once and exported.
    # No raw full dataset is read, so source-value identity cannot be fully re-audited.
    params=m["models"]["RF"]["best_params"]
    meta=read_json(base/"models"/("collision"+tag)/"RF_metadata.json")
    require(meta["features"]==FEATURES and meta["target"]==TARGET and
        meta["model"]=="RF" and meta["positive_class"]==1 and
        meta["quick"]==quick and meta["sklearn_version"]==sklearn.__version__ and
        meta["best_params"]==params and meta["threshold"]==m["models"]["RF"]["threshold"],
        "RF metadata mismatch")
    require(set(params)=={"class_weight","max_depth","max_features","min_samples_leaf","n_estimators"},
        "Unexpected RF hyperparameter schema")
    ref=pd.read_csv(tr/"validation_metrics.csv")
    rf=ref[ref.model=="RF"]
    require(len(rf)==1 and np.isclose(rf.iloc[0].threshold,meta["threshold"],rtol=0,atol=1e-12),
        "RF reference threshold mismatch")
    hashes={f:digest(tr/f) for f in ("train.csv","validation.csv","split_indices.csv","training_manifest.json","validation_metrics.csv")}
    return m,parts,params,rf.iloc[0],hashes

def probability(model,X):
    p=model.predict_proba(X)[:,list(model.classes_).index(1)]
    require(np.isfinite(p).all() and ((p>=0)&(p<=1)).all(),"Invalid score")
    return p

def threshold_search(y,p):
    # Identical breakpoint search and tie-breaking to 03_train_models.py.
    y=np.asarray(y,dtype=int); p=np.asarray(p)
    order=np.argsort(-p,kind="stable")
    s,labels=p[order],y[order]
    ends=np.r_[np.flatnonzero(s[:-1]!=s[1:]),len(s)-1]
    tp=np.cumsum(labels)[ends]; fp=ends+1-tp; fn=y.sum()-tp
    f2=5*tp/(5*tp+4*fn+fp); recall=tp/y.sum(); precision=tp/(tp+fp)
    thresholds=s[ends]
    best=np.lexsort((thresholds,precision,recall,f2))[-1]
    table=pd.DataFrame(dict(threshold=thresholds,f2=f2,recall=recall,precision=precision,
        tp=tp,fp=fp,fn=fn,selected=np.arange(len(ends))==best))
    return float(thresholds[best]),table

def metrics(y,p,t):
    pred=(p>=t).astype(int)
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return dict(threshold=t,accuracy=accuracy_score(y,pred),
        precision=precision_score(y,pred,zero_division=0),
        recall=recall_score(y,pred,zero_division=0),
        f1=f1_score(y,pred,zero_division=0),
        f2=fbeta_score(y,pred,beta=2,zero_division=0),
        roc_auc=roc_auc_score(y,p),average_precision=average_precision_score(y,p),
        specificity=tn/(tn+fp),false_negative_rate=fn/(fn+tp),
        false_positive_rate=fp/(tn+fp),tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp))

def benchmark(model,X,repeats):
    rows=[]
    for size in [1,len(X)]:
        batch=X.iloc[:size]
        for _ in range(3):
            probability(model,batch)
        for i in range(repeats):
            start=time.perf_counter_ns()
            probability(model,batch)
            rows.append(dict(batch_size=size,repeat=i+1,batch_ms=(time.perf_counter_ns()-start)/1e6))
    return rows

def figures(out,summary,comparison,probs,y,timing,searches):
    folder=out/"figures"; folder.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size":10,"pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False})
    def save(fig,name):
        fig.tight_layout()
        fig.savefig(folder/(name+".png"),dpi=300,bbox_inches="tight")
        fig.savefig(folder/(name+".pdf"),bbox_inches="tight")
        plt.close(fig)
    def bars(frame,title,ylabel,name,lim=None):
        ax=frame.plot.bar(figsize=(8,4),rot=0)
        ax.set(title=title,ylabel=ylabel,xlabel="Feature group")
        if lim: ax.set_ylim(*lim)
        ax.legend(loc="upper center",bbox_to_anchor=(.5,-.17),ncol=min(4,len(frame.columns)))
        save(ax.figure,name)
    bars(summary[["accuracy","precision","recall","f1","f2","roc_auc","average_precision"]].T,
        "Validation performance by feature representation","Score","01_ablation_performance",(0,1.05))
    fig,ax=plt.subplots(figsize=(5.5,4.5))
    for g,p in probs.items():
        fpr,tpr,_=roc_curve(y,p)
        ax.plot(fpr,tpr,label=f"{g} (AUC={summary.loc[g,'roc_auc']:.3f})")
    ax.plot([0,1],[0,1],"--",label="Chance")
    ax.set(title="Validation ROC curves",xlabel="False positive rate",ylabel="True positive rate"); ax.legend()
    save(fig,"02_roc_curves")
    fig,ax=plt.subplots(figsize=(5.5,4.5))
    for g,p in probs.items():
        prec,rec,_=precision_recall_curve(y,p)
        ax.plot(rec,prec,label=f"{g} (AP={summary.loc[g,'average_precision']:.3f})")
    ax.axhline(np.mean(y),linestyle="--",label="Prevalence")
    ax.set(title="Validation precision-recall curves",xlabel="Recall",ylabel="Precision"); ax.legend()
    save(fig,"03_pr_curves")
    fig,axes=plt.subplots(1,3,figsize=(10,3.6))
    for ax,(g,r) in zip(axes,summary.iterrows()):
        cm=np.array([[r.tn,r.fp],[r.fn,r.tp]],int)
        ax.imshow(cm,cmap="Blues",vmin=0,vmax=len(y))
        for (i,j),v in np.ndenumerate(cm):
            ax.text(j,i,str(v),ha="center",va="center",color="white" if v>len(y)/2 else "black")
        ax.set(title=g,xticks=[0,1],yticks=[0,1],xticklabels=["Safe","Collision"],
            yticklabels=["Safe","Collision"],xlabel="Predicted",ylabel="Actual")
    fig.suptitle("Validation confusion matrices (tuned thresholds)")
    save(fig,"04_confusion_matrices")
    bars(summary[["false_negative_rate","false_positive_rate"]],
        "Validation collision error rates","Rate","05_error_rates",(0,1))
    fig,axes=plt.subplots(1,2,figsize=(8,4))
    for ax,k in zip(axes,["recall","f2"]):
        comparison.pivot(index="group",columns="mode",values=k).reindex(GROUPS)[["default","tuned"]].plot.bar(ax=ax,rot=0)
        ax.set(title=k.upper(),ylim=(0,1.05),xlabel="Feature group",ylabel="Score")
    fig.suptitle("Validation threshold optimization (exploratory)")
    save(fig,"06_threshold_comparison")
    fig,axes=plt.subplots(1,2,figsize=(8,4))
    for ax,(size,d) in zip(axes,timing.groupby("batch_size")):
        d=d.set_index("group").reindex(GROUPS)
        ax.bar(d.index,d.median_ms_per_sample)
        ax.set(title=f"Batch size {size}",ylabel="Median ms per sample",xlabel="Feature group")
    fig.suptitle("Local validation inference benchmark")
    save(fig,"07_inference_time")
    fig,ax=plt.subplots(figsize=(6,4))
    for g,d in searches.items():
        d=d.sort_values("threshold")
        ax.plot(d.threshold,d.f2,label=g)
        b=d[d.selected].iloc[0]; ax.scatter(b.threshold,b.f2,s=24)
    ax.set(title="Validation F2 by decision threshold",xlabel="Candidate threshold",ylabel="F2-score")
    ax.legend(); save(fig,"08_threshold_search")

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base",type=Path,default=BASE)
    parser.add_argument("--quick",action="store_true")
    args=parser.parse_args()
    base=args.base.resolve(); tag="_quick" if args.quick else ""
    out=base/"results"/("ablation"+tag)
    m,parts,params,ref,hashes=audit(base,args.quick)
    out.mkdir(parents=True,exist_ok=True)
    (out/"ablation_manifest.json").unlink(missing_ok=True)
    train,val=parts["train"],parts["validation"]
    y=val[TARGET]; preds=val[["row_id",TARGET]].copy()
    rows=[]; comparisons=[]; searches={}; probs={}; times=[]; roc_rows=[]; pr_rows=[]; importance=[]
    print(f"Train: {len(train)} | Validation: {len(val)} | Test data: not loaded",flush=True)
    print("Fixed RF parameters:",params,flush=True)
    for group,features in GROUPS.items():
        print("Training",group,flush=True)
        model=RandomForestClassifier(random_state=SEED,n_jobs=1,**params)
        start=time.perf_counter()
        model.fit(train[features],train[TARGET])
        elapsed=time.perf_counter()-start
        X=val[features]; p=probability(model,X); probs[group]=p
        t,search=threshold_search(y,p); searches[group]=search
        for mode,th in [("default",.5),("tuned",t)]:
            result=metrics(y,p,th)
            comparisons.append(dict(group=group,dimension=len(features),mode=mode,**result))
            preds[f"{group}_{mode}_prediction"]=(p>=th).astype(int)
            if mode=="tuned":
                rows.append(dict(group=group,dimension=len(features),training_seconds=elapsed,**result))
        preds[f"{group}_probability"]=p
        times.extend(dict(group=group,**r) for r in benchmark(model,X,10 if args.quick else 30))
        fpr,tpr,th=roc_curve(y,p)
        roc_rows.extend(dict(group=group,fpr=a,tpr=b,threshold=c) for a,b,c in zip(fpr,tpr,th))
        prec,rec,th=precision_recall_curve(y,p)
        pr_rows.extend(dict(group=group,precision=a,recall=b,threshold=c) for a,b,c in zip(prec,rec,np.r_[th,np.nan]))
        importance.extend(dict(group=group,feature=f,importance=v) for f,v in zip(features,model.feature_importances_))
        print(f"{group}: validation F2={rows[-1]['f2']:.6f}, recall={rows[-1]['recall']:.6f}, threshold={t:.17g}",flush=True)
    summary=pd.DataFrame(rows).set_index("group")
    comparison=pd.DataFrame(comparisons)
    rawtime=pd.DataFrame(times)
    timing=rawtime.groupby(["group","batch_size"],sort=False).batch_ms.agg(
        repeats="count",median_batch_ms="median",p95_batch_ms=lambda s:np.percentile(s,95)).reset_index()
    timing["median_ms_per_sample"]=timing.median_batch_ms/timing.batch_size
    timing["throughput_samples_s"]=1000/timing.median_ms_per_sample
    # Stage-03 reference comparison is diagnostic: the exported feature values
    # may differ by last-bit rounding from the original in-memory training data.
    reference=pd.DataFrame([dict(metric=k,stage03_RF=float(ref[k]),ablation_18D=float(summary.loc["18D",k]),
        difference=float(summary.loc["18D",k]-ref[k])) for k in
        ["threshold","accuracy","precision","recall","f1","f2","roc_auc","average_precision","tn","fp","fn","tp"]])
    delta=[]
    for a,b in [("6D","9D"),("9D","18D"),("6D","18D")]:
        for k in ["accuracy","precision","recall","f1","f2","roc_auc","average_precision","false_negative_rate","false_positive_rate"]:
            delta.append(dict(from_group=a,to_group=b,metric=k,difference=summary.loc[b,k]-summary.loc[a,k]))
    summary.to_csv(out/"ablation_metrics.csv")
    comparison.to_csv(out/"threshold_comparison.csv",index=False)
    comparison[["group","mode","threshold","tn","fp","fn","tp"]].to_csv(out/"confusion_matrices.csv",index=False)
    preds.to_csv(out/"validation_predictions.csv",index=False)
    pd.concat([d.assign(group=g) for g,d in searches.items()],ignore_index=True).to_csv(out/"threshold_search.csv",index=False)
    timing.to_csv(out/"inference_time.csv",index=False)
    rawtime.to_csv(out/"inference_time_repeats.csv",index=False)
    pd.DataFrame(roc_rows).to_csv(out/"roc_curve_points.csv",index=False)
    pd.DataFrame(pr_rows).to_csv(out/"pr_curve_points.csv",index=False)
    pd.DataFrame(importance).to_csv(out/"feature_importance.csv",index=False)
    reference.to_csv(out/"stage03_rf_reference.csv",index=False)
    pd.DataFrame(delta).to_csv(out/"feature_group_deltas.csv",index=False)
    figures(out,summary,comparison,probs,y,timing,searches)
    manifest=dict(status="complete",quick=args.quick,seed=SEED,rf_parameters=params,
        groups=GROUPS,train_samples=len(train),validation_samples=len(val),
        test_data_loaded=False,test_used_for_selection=False,formal_models_modified=False,
        new_models_saved=False,source_sha256_recorded_in_stage03=m["sha256"],
        input_sha256=hashes,sklearn_version=sklearn.__version__,python=platform.python_version(),
        platform=platform.platform(),threshold_rule="stage03 breakpoint F2 maximization; ties recall, precision, threshold",
        thresholds={g:float(summary.loc[g,"threshold"]) for g in GROUPS},
        timing_scope="predict_proba and score validation only; no feature generation or MATLAB IPC",
        limitations=["Validation is used for threshold optimization and reporting, not independent testing.",
        "RF parameters were originally optimized for 18D; this is a fixed-parameter comparison.",
        "Only split membership and development data are audited; held-out features/labels and original full CSV are not loaded.",
        "18D refit may differ from stage03 due to CSV floating-point round trips.",
        "Feature dimensions affect max_features candidate counts even with the same fractional parameter."])
    (out/"ablation_summary.txt").write_text(
        "Exploratory training/validation feature ablation\n"+summary.to_string()+
        "\n\nNo held-out test data loaded. Formal RF unchanged.\n"+
        "\n".join(manifest["limitations"]),encoding="utf-8")
    (out/"ablation_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print(summary[["accuracy","precision","recall","f1","f2","roc_auc","average_precision","false_negative_rate"]].to_string())
    print("Feature ablation completed successfully.")
    print("Formal RF model unchanged. Test data not loaded.")
    print("Output:",out)

if __name__=="__main__":
    main()
