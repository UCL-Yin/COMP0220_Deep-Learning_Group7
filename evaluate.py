"""Audit official split predictions and produce the coursework's comparison tables and figures."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from energy import Run

ROOT = Path(__file__).resolve().parent
MODELS = {"A": ("majority", "text_cnn", "image", "concat_cnn", "concat_lstm"),
          "B": ("text_cnn", "image", "concat_ce", "concat_weighted"),
          "C": ("simple", "gate", "gate_dropout")}
DISPLAY = {"majority": "Majority", "text_cnn": "TextCNN", "image": "Image",
           "concat_cnn": "Fusion CNN", "concat_lstm": "Fusion BiLSTM",
           "concat_ce": "Fusion CE", "concat_weighted": "Weighted fusion",
           "simple": "Simple", "gate": "Gate", "gate_dropout": "Gate + dropout"}
SHORT = {"informative":"Inf.", "not_informative":"Non-inf.",
         "affected_individuals":"People", "infrastructure_and_utility_damage":"Infra.",
         "rescue_volunteering_or_donation_effort":"Rescue", "other_relevant_information":"Other",
         "not_humanitarian":"Non-human."}
CONDITIONS = ("complete","image25","image50","text25","text50")
SEEDS = (0,1,2)
COLORS = ("#3c7180","#cc8150","#4e598a","#268170","#a4526a")


def get_rows(path, delimiter=","):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter=delimiter, quoting=csv.QUOTE_NONE if delimiter=="\t" else csv.QUOTE_MINIMAL))


def save_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def get_official(root):
    tables = {}
    for part, name in (("A","informative"),("B","humanitarian")):
        for split in ("train","dev","test"):
            file = root / f"task_{name}_text_img_agreed_lab_{split}.tsv"
            rows = get_rows(file, "\t")
            if part=="B":
                # Apply the paper's five-class merges after the release agreement filter.
                merged = {"injured_or_dead_people":"affected_individuals",
                          "missing_or_found_people":"affected_individuals",
                          "vehicle_damage":"infrastructure_and_utility_damage"}
                rows = [dict(r,label=merged.get(r["label"],r["label"])) for r in rows]
            if len({r["image_id"] for r in rows}) != len(rows):
                raise ValueError(f"Nonunique image ID in {file}")
            tables[part,split] = rows
    for split in ("train","dev","test"):
        tables["C",split] = tables["A",split]
    if [[len(tables[p,s]) for s in ("train","dev","test")] for p in ("A","B")] != [[9601,1573,1534],[6126,998,955]]:
        raise ValueError("Official split counts differ from the assessment.")
    if sum(r["label"]=="affected_individuals" for r in tables["B","test"]) != 9:
        raise ValueError("The agreed humanitarian test split must contain nine affected individuals.")
    return tables


def load_selection(results, output):
    """Freeze plot/case representatives using validation before loading any test predictions."""
    meta, reps, dev_means = {}, {}, {}
    for part, models in MODELS.items():
        for model in models:
            values = []
            for seed in ((0,) if model=="majority" else SEEDS):
                path = results/"metrics"/f"{part}__{model}__{seed}.json"
                m = json.loads(path.read_text(encoding="utf-8-sig"))
                if (m["part"],m["model"],int(m["seed"])) != (part,model,seed):
                    raise ValueError(f"Metadata identifier mismatch in {path}")
                meta[part,model,seed] = m
                values.append((float(m["validation_macro_f1"]),seed))
            reps[part,model] = sorted(values)[len(values)//2][1]
            dev_means[part,model] = np.mean([x for x,_ in values])
    lock=json.loads((results/"selection.json").read_text(encoding="utf-8"))
    for (part,model),seed in reps.items():
        if lock["parts"][part]["models"][model]["median_seed"]!=seed:
            raise ValueError(f"Training-time median selection differs for {part}/{model}")
    case_models = {"A":"concat_cnn",
                   "B":max(("concat_ce","concat_weighted"),key=lambda m:dev_means["B",m])}
    write_json(output/"validation_selection.json",
               {"selection":"Median validation macro-F1, breaking ties by seed. Part C averages the five validation conditions.",
                "representatives":{part:{m:reps[part,m] for m in models} for part,models in MODELS.items()},
                "case_models":case_models,
                "case_policy":"A: fixed CNN fusion, compared with same-seed branches. Prefer three helps and three failures with different branch patterns. B: fusion loss selected by mean validation macro-F1. Prefer four distinct reference classes, starting with affected individuals. Stable image-ID hash breaks sampling ties."})
    return meta, reps, case_models


def confusion(y, pred, k):
    return np.bincount(y*k+pred, minlength=k*k).reshape(k,k)


def ratio(n, d):
    return np.divide(n,d,out=np.zeros_like(n,dtype=float),where=d!=0)


def metrics(cm):
    tp = cm.diagonal()
    actual,called = cm.sum(1),cm.sum(0)
    p,r,f = ratio(tp,called),ratio(tp,actual),ratio(2*tp,actual+called)
    return dict(accuracy=tp.sum()/cm.sum(), macro_f1=f.mean(), weighted_f1=(f@actual)/cm.sum()), (p,r,f)


def truth_value(x):
    if x in ("1","True","true","1.0"): return True
    if x in ("0","False","false","0.0"): return False
    raise ValueError(f"Unknown availability flag {x!r}")


def check_predictions(rows, official, labels):
    lookup = {r["image_id"]:r for r in rows}
    if len(rows)!=len(official) or len(lookup)!=len(rows):
        raise ValueError("Pair count or unique image identifiers differ from the official split.")
    order = [lookup[r["image_id"]] for r in official]
    if any(any(row[key]!=ref[raw] for key,raw in (("tweet_id","tweet_id"),("label","label"),("event","event_name")))
           for row,ref in zip(order,official)):
        raise ValueError("Tweet ID, event or target differs from the official table.")
    p = np.asarray([[float(r[f"p_{c}"]) for c in labels] for r in order])
    recorded = np.asarray([labels.index(r["pred"]) for r in order],dtype=int)
    if (not np.isfinite(p).all() or p.min() < 0 or p.max() > 1
            or not np.allclose(p.sum(1),1,atol=2e-5,rtol=0)
            or not np.allclose(p.max(1),p[np.arange(len(order)),recorded],atol=1e-6,rtol=0)
            or not np.allclose(p.max(1),[float(r["confidence"]) for r in order],atol=2e-5,rtol=0)):
        raise ValueError("Saved probabilities disagree with probability or prediction constraints.")
    masks = np.array([[truth_value(r[k]) for k in ("text_available","image_available")] for r in order],dtype=bool)
    y = np.asarray([labels.index(r["label"]) for r in order],dtype=int)
    return y,recorded,masks


def average(rows, keys, measures):
    grouped=defaultdict(list)
    for row in rows:
        grouped[tuple(row[k] for k in keys)].append(row)
    summaries=[]
    for values, observations in grouped.items():
        summary=dict(zip(keys,values),n_seeds=len(observations))
        for field in measures:
            values_ = np.array([r[field] for r in observations])
            summary[field+"_mean"] = float(values_.mean())
            summary[field+"_sd"] = float(values_.std(ddof=1)) if len(values_)>1 else None
        summaries.append(summary)
    return summaries


def evaluate_predictions(results, tables, meta, reps, output):
    summary, classes, cm_rows, curves, masks_eval, masked_subsets = [], [], [], [], [], []
    tests, mask_ref, median_matrices = {},{},{}
    for (part,model,seed),m in meta.items():
        labels=m["classes"]
        path=results/"predictions"/f"{part}__{model}__{seed}.csv"
        if hashlib.sha256(path.read_bytes()).hexdigest()!=m["predictions_sha256"]:
            raise ValueError(f"Prediction file hash mismatch for {path}")
        groups=defaultdict(list)
        for row in get_rows(path):
            groups[row["split"],row["condition"]].append(row)
        expected={(s,c) for s in ("dev","test") for c in (CONDITIONS if part=="C" else ("complete",))}
        if set(groups)!=expected:
            raise ValueError(f"Unexpected split or missingness condition in {path}")
        val_scores=[]
        for split,cond in sorted(expected):
            source=tables[part,split]
            y,pred,mask=check_predictions(groups[split,cond],source,labels)
            cm=confusion(y,pred,len(labels))
            scores,(precision,recall,f1)=metrics(cm)
            claimed=m["scores"][split][cond]
            for key,value in scores.items():
                if not np.isclose(value,claimed[key],atol=2e-6,rtol=0):
                    raise ValueError(f"{key} disagrees for {part} {model} {seed} {split} {cond}")
            if not np.array_equal(cm, claimed["confusion"]):
                raise ValueError(f"Confusion counts disagree for {path}/{split}/{cond}")
            for j, label in enumerate(labels):
                per_class = claimed["per_class"][label]
                expected_class = (precision[j], recall[j], f1[j], cm[j].sum(), cm[j,j])
                saved_class = [per_class[k] for k in ("precision","recall","f1","support","correct")]
                if not np.allclose(saved_class, expected_class, atol=2e-6, rtol=0):
                    raise ValueError(f"Class {label} disagrees for {path}/{split}/{cond}")
            if part=="C":
                if (split,cond) not in mask_ref:
                    mask_ref[split,cond]=mask
                if not np.array_equal(mask,mask_ref[split,cond]):
                    raise ValueError("C masks differ between seeds or models.")
                t,i = (~mask).sum(0)
                target_fraction=(int(cond[-2:])/100 if cond!="complete" else 0.)
                removed=i if cond.startswith("image") else t
                if (abs(removed-target_fraction*len(mask))>1
                        or t+i!=removed or np.any(~mask.all(1)) and cond=="complete"):
                    raise ValueError(f"Unexpected mask count for {split}/{cond}: {t},{i}")
                if model=="simple" and seed==0:
                    masks_eval.append(dict(split=split,condition=cond,n=len(mask),missing_text=t,missing_image=i,
                                           ordered_mask_sha256=hashlib.sha256(mask.tobytes()).hexdigest()))
                if split=="test" and cond!="complete":
                    affected=~mask.all(1)
                    sub,_=metrics(confusion(y[affected],pred[affected],len(labels)))
                    masked_subsets.append(dict(model=model,seed=seed,condition=cond,n=int(affected.sum()),**sub))
            elif not mask.all():
                raise ValueError("A/B must use complete inputs.")
            if split=="dev":
                val_scores.append(scores["macro_f1"])
            else:
                tests[part,model,seed,cond] = pred
            base=dict(part=part,model=model,seed=seed,split=split,condition=cond)
            summary.append(dict(base,n=len(y),validation_selection_score=m["validation_macro_f1"],
                                selected_epoch=m["best_epoch"],epochs_completed=m["epochs_completed"],
                                trainable_params=m["trainable_params"],training_seconds=m["training_seconds"],
                                **scores))
            for j,lab in enumerate(labels):
                classes.append(dict(base,label=lab,correct=cm[j,j],support=cm[j].sum(),
                                    precision=precision[j],recall=recall[j],f1=f1[j]))
                if reps[part,model]==seed:
                    for k,to in enumerate(labels):
                        cm_rows.append(dict(base,reference=lab,predicted=to,count=cm[j,k]))
            if reps[part,model]==seed and split=="test":
                median_matrices[part,model,cond] = (cm,labels,seed)
        if not np.isclose(np.mean(val_scores),m["validation_macro_f1"],atol=2e-6,rtol=0):
            raise ValueError(f"Selection metric differs for {path}")
        for epoch in m["history"]:
            curves.append(dict(part=part,model=model,seed=seed,epoch=epoch["epoch"],train_loss=epoch["train_loss"],
                               validation_macro_f1=epoch["val_macro_f1"],selected_epoch=m["best_epoch"]))
    for split in ("dev", "test"):
        official_ids = [r["image_id"] for r in tables["C",split]]
        declared = defaultdict(dict)
        for row in get_rows(results/"masks"/f"{split}.csv"):
            condition, ident = row["condition"], row["image_id"]
            if ident in declared[condition]:
                raise ValueError(f"Duplicate mask declaration for {split}/{condition}/{ident}")
            declared[condition][ident] = [truth_value(row[k]) for k in ("text_available","image_available")]
        if set(declared) != set(CONDITIONS):
            raise ValueError(f"Incomplete mask declarations for {split}")
        for condition, lookup in declared.items():
            if set(lookup) != set(official_ids) or not np.array_equal(
                np.asarray([lookup[ident] for ident in official_ids]), mask_ref[split,condition]
            ):
                raise ValueError(f"Predicted availability differs from saved masks for {split}/{condition}")
        for pct in (25,50):
            if not np.array_equal(mask_ref[split,f"text{pct}"][:,0],mask_ref[split,f"image{pct}"][:,1]):
                raise ValueError(f"Different pair assignments for text and image at {pct}% in {split}")
        if np.any(~mask_ref[split,"text25"][:,0] & mask_ref[split,"text50"][:,0]):
            raise ValueError(f"Non-nested removal assignments in {split}")
    save_csv(output/"seed_scores.csv",summary)
    save_csv(output/"class_scores.csv",classes)
    save_csv(output/"median_seed_confusions.csv",cm_rows)
    save_csv(output/"learning_curves.csv",curves)
    save_csv(output/"fixed_mask_check.csv",masks_eval)
    save_csv(output/"masked_subset_scores.csv",masked_subsets)
    pooled=average(summary,("part","model","split","condition"),
                   ("validation_selection_score","accuracy","macro_f1","weighted_f1","training_seconds","selected_epoch"))
    per_class=average(classes,("part","model","split","condition","label"),("precision","recall","f1","correct"))
    save_csv(output/"aggregate_scores.csv",pooled)
    save_csv(output/"aggregate_class_scores.csv",per_class)
    return summary,classes,pooled,per_class,median_matrices,tests


def intervals(tables, meta, predictions, output, replicates=2000):
    """Fixed-seed inference with paired tweet-cluster percentile intervals."""
    comparisons={"A":[("concat_cnn","text_cnn"),("concat_cnn","image"),("concat_lstm","concat_cnn")],
                 "B":[("concat_weighted","concat_ce")],
                 "C":[("gate_dropout","simple"),("gate_dropout","gate"),("gate","simple")]}
    out=[]
    for part,pairs in comparisons.items():
        ref=tables[part,"test"]
        labels=meta[part,pairs[0][0],0]["classes"]
        k=len(labels)
        y=np.array([labels.index(r["label"]) for r in ref])
        clusters,ix=np.unique([r["tweet_id"] for r in ref],return_inverse=True)
        models=sorted({m for pair in pairs for m in pair})
        conds=CONDITIONS if part=="C" else ("complete",)
        keys=[(c,m,s) for c in conds for m in models for s in SEEDS]
        cells=np.array([y*k+predictions[part,m,s,c] for c,m,s in keys],dtype=np.int32)
        boot=np.empty((replicates,len(keys)))
        rng=np.random.default_rng(220)
        for b in range(replicates):
            multiplicity=np.bincount(rng.integers(len(clusters),size=len(clusters)),minlength=len(clusters))[ix]
            for j, codes in enumerate(cells):
                cm=np.bincount(codes,weights=multiplicity,minlength=k*k).reshape(k,k)
                boot[b,j]=ratio(2*cm.diagonal(),cm.sum(0)+cm.sum(1)).mean()
        for c in conds:
            for a,b in pairs:
                aa=[keys.index((c,a,s)) for s in SEEDS]; bb=[keys.index((c,b,s)) for s in SEEDS]
                diffs=(boot[:,aa]-boot[:,bb]).mean(1)
                point=np.mean([metrics(confusion(y,predictions[part,a,s,c],k))[0]["macro_f1"]
                              -metrics(confusion(y,predictions[part,b,s,c],k))[0]["macro_f1"] for s in SEEDS])
                lo,hi=np.quantile(diffs,[.025,.975])
                out.append(dict(part=part,condition=c,model=a,comparator=b,delta_macro_f1=point,lower=lo,upper=hi,
                                replicates=replicates,n_pairs=len(y),n_tweets=len(clusters)))
        if part=="C":
            for a,b in pairs:
                aa=[keys.index((c,a,s)) for c in conds[1:] for s in SEEDS]
                bb=[keys.index((c,b,s)) for c in conds[1:] for s in SEEDS]
                lo,hi=np.quantile((boot[:,aa]-boot[:,bb]).mean(1),[.025,.975])
                point=np.mean([r["delta_macro_f1"] for r in out if r["part"]=="C" and
                               r["model"]==a and r["comparator"]==b and r["condition"] in conds[1:]])
                out.append(dict(part=part,condition="incomplete_mean",model=a,comparator=b,delta_macro_f1=point,
                                lower=lo,upper=hi,replicates=replicates,n_pairs=len(y),n_tweets=len(clusters)))
    save_csv(output/"paired_intervals.csv",out)
    return out


def select_cases(tables, predictions, meta, reps, case_models):
    cases=[]
    for part,model in case_models.items():
        seed=reps[part,model]
        labels=meta[part,model,seed]["classes"]
        truth=tables[part,"test"]
        text=predictions[part,"text_cnn",seed,"complete"]
        image=predictions[part,"image",seed,"complete"]
        fusion=predictions[part,model,seed,"complete"]
        candidates=[]
        for i,r in enumerate(truth):
            ref=r["label"]; txt,im,pred=labels[text[i]],labels[image[i]],labels[fusion[i]]
            item=dict(part=part,case_id=hashlib.sha256(r["image_id"].encode()).hexdigest()[:10],
                      image_id=r["image_id"],tweet_id=r["tweet_id"],event=r["event_name"],
                      model=model,seed=seed,label=ref,text_prediction=txt,image_prediction=im,fusion_prediction=pred)
            pattern=(txt==ref,im==ref)
            if part=="A":
                if pred==ref and not all(pattern): item["outcome"]="help"
                elif pred!=ref and any(pattern): item["outcome"]="failure"
                else: continue
                item["pattern"]=str(tuple(map(int,pattern)))
            elif pred!=ref:
                item["outcome"]="error";item["pattern"]=ref
            else: continue
            candidates.append(item)
        candidates.sort(key=lambda r:r["case_id"])
        if part=="A":
            for outcome,priorities in (("help",("(0, 0)","(0, 1)","(1, 0)")),
                                      ("failure",("(1, 1)","(0, 1)","(1, 0)"))):
                used_events=set()
                for wanted in priorities:
                    pool=[r for r in candidates if r["outcome"]==outcome and r not in cases]
                    if pool:
                        chosen=min(pool,key=lambda r:(r["pattern"]!=wanted,r["event"] in used_events,r["case_id"]))
                        cases.append(chosen);used_events.add(chosen["event"])
        else:
            for category in ("affected_individuals","infrastructure_and_utility_damage","rescue_volunteering_or_donation_effort",
                             "other_relevant_information","not_humanitarian"):
                pool=[r for r in candidates if r["label"]==category]
                if pool:
                    chosen=min(pool,key=lambda r:(r["event"] in {s["event"] for s in cases if s["part"]=="B"},r["case_id"]))
                    cases.append(chosen)
                if sum(r["part"]=="B" for r in cases)==4:break
    return cases


def branch_outcomes(tables, tests, meta, output):
    rows=[]
    for part, models in (("A",("concat_cnn","concat_lstm")),("B",("concat_ce","concat_weighted"))):
        for model in models:
            for seed in SEEDS:
                labels=meta[part,model,seed]["classes"]
                target=np.array([labels.index(r["label"]) for r in tables[part,"test"]])
                vs=[tests[part,m,seed,"complete"]==target for m in ("text_cnn","image",model)]
                for tc in (0,1):
                    for ic in (0,1):
                        for fc in (0,1):
                            count=np.sum((vs[0]==tc) & (vs[1]==ic) & (vs[2]==fc))
                            rows.append(dict(part=part,model=model,seed=seed,text_correct=tc,
                                             image_correct=ic,fusion_correct=fc,n=count))
    save_csv(output/"branch_outcomes.csv",rows)


def image_reuse_sensitivity(tables, tests, meta, hash_manifest, output):
    hashes=json.loads(hash_manifest.read_text(encoding="utf-8"))
    rows=[]
    for part in ("A","B"):
        seen={hashes[r["image"]] for s in ("train","dev") for r in tables[part,s]}
        test=tables[part,"test"]
        novel=np.array([hashes[r["image"]] not in seen for r in test])
        for model in MODELS[part]:
            for seed in ((0,) if model=="majority" else SEEDS):
                labs=meta[part,model,seed]["classes"]
                y=np.array([labs.index(r["label"]) for r in test])
                pred=tests[part,model,seed,"complete"]
                for subgroup,keep in (("official",np.ones(len(test),bool)),("novel_bytes",novel)):
                    scores,_=metrics(confusion(y[keep],pred[keep],len(labs)))
                    rows.append(dict(part=part,model=model,seed=seed,subset=subgroup,n=int(keep.sum()),**scores))
    save_csv(output/"image_reuse_sensitivity.csv",rows)


def chart_matrices(matrices,folder):
    for part in ("A","B","C"):
        keys=[(m,c) for m in MODELS[part] for c in (CONDITIONS if part=="C" else ("complete",))]
        columns=5 if part=="C" else (3 if part=="A" else 2)
        rows=(len(keys)+columns-1)//columns
        dim=(columns*(2 if part=="C" else 2.15),rows*(1.75 if part=="C" else 2.0))
        fig, axes=plt.subplots(rows,columns,figsize=dim,squeeze=False,layout="constrained")
        for ax,(model,cond) in zip(axes.flat,keys):
            cm,labels,seed=matrices[part,model,cond]
            share=ratio(cm,cm.sum(1)[:,None])
            ax.imshow(share,vmin=0,vmax=1,cmap="Blues",aspect="auto")
            for i in range(len(labels)):
                for j in range(len(labels)):
                    ax.text(j,i,str(cm[i,j]),ha="center",va="center",fontsize=7.5,
                            color="white" if share[i,j]>.52 else "#173750")
            ax.set_xticks(range(len(labels)), [SHORT[v] for v in labels],fontsize=7,rotation=28,ha="right")
            ax.set_yticks(range(len(labels)), [SHORT[v] for v in labels],fontsize=7)
            ax.set_title(f"{DISPLAY[model]} · {seed}"+(f" · {cond}" if part=="C" else ""),fontsize=9,loc="left")
            ax.tick_params(length=0)
            for spine in ax.spines.values():spine.set_visible(False)
        for ax in list(axes.flat)[len(keys):]:ax.axis("off")
        fig.savefig(folder/f"confusion_{part}.pdf",bbox_inches="tight")
        plt.close(fig)


def chart_history(meta,reps,folder):
    for part,models in MODELS.items():
        fig,axes=plt.subplots(1,2,figsize=(6.5,2.35),layout="constrained")
        for j,model in enumerate(m for m in models if m!="majority"):
            s=reps[part,model]; m=meta[part,model,s]
            history=m["history"]; epochs=[e["epoch"] for e in history]
            for ax,key in zip(axes,("train_loss","val_macro_f1")):
                ys=[e[key] for e in history]
                ax.plot(epochs,ys,lw=1.35,color=COLORS[j],label=DISPLAY[model])
                i=epochs.index(m["best_epoch"]); ax.scatter(epochs[i],ys[i],s=17,color=COLORS[j])
            for ax in axes:
                ax.set_xlabel("Epoch");ax.spines[["top","right"]].set_visible(False);ax.grid(axis="y",alpha=.18)
        axes[0].set_title("Training objective",loc="left");axes[1].set_title("Validation macro-F1",loc="left")
        axes[1].legend(fontsize=6.4,frameon=False,ncol=2)
        fig.savefig(folder/f"learning_{part}.pdf",bbox_inches="tight");plt.close(fig)


def report_tables(meta,reps,aggregate,per_class,classes,matrices,output,table_dir):
    table_dir.mkdir(parents=True,exist_ok=True)
    scores={(r["part"],r["model"],r["condition"]):r for r in aggregate if r["split"]=="test"}
    pcs={(r["part"],r["model"],r["label"]):r for r in per_class
         if r["split"]=="test" and r["condition"]=="complete"}
    def pm(row, metric):
        mean,sd=row[metric+"_mean"],row[metric+"_sd"]
        return f"{mean:.3f}" if sd is None else f"{mean:.3f} $\\pm$ {sd:.3f}"
    def table(name, spec, header, rows):
        contents=["\\begin{tabular}{@{}"+spec+"@{}}","\\toprule",
                  " & ".join(header)+r" \\ \midrule"]
        contents+=[" & ".join(map(str,r))+r" \\" for r in rows]
        contents+=["\\bottomrule",r"\end{tabular}"]
        (table_dir/f"{name}.tex").write_text("\n".join(contents)+"\n",encoding="utf-8")
    a,b=[],[]
    for model in MODELS["A"]:
        r=scores["A",model,"complete"]; pos=pcs["A",model,"informative"]
        a.append([DISPLAY[model],pm(r,"macro_f1"),pm(r,"accuracy"),pm(pos,"precision"),pm(pos,"recall")])
    table("a_scores","lrrrr",["Model","Macro-$F_1$","Accuracy","Precision$^{+}$","Recall$^{+}$"],a)
    for model in MODELS["B"]:
        r=scores["B",model,"complete"]
        b.append([DISPLAY[model],pm(r,"macro_f1"),pm(r,"weighted_f1"),pm(r,"accuracy")])
    table("b_scores","lrrr",["Model","Macro-$F_1$","Weighted $F_1$","Accuracy"], b)
    rows=[]
    for lab in meta["B","concat_ce",0]["classes"]:
        support=next(r["support"] for r in classes if r["part"]=="B" and r["label"]==lab and r["split"]=="test")
        row=[SHORT[lab],support,f"{pcs['B','text_cnn',lab]['f1_mean']:.3f}",f"{pcs['B','image',lab]['f1_mean']:.3f}"]
        for m in ("concat_ce","concat_weighted"):
            q=pcs["B",m,lab]
            row.extend([f"{q[metric+'_mean']:.3f}" for metric in ("precision","recall","f1")])
        rows.append(row)
    table("b_perclass","lrrrrrrrrr",["Class","$n$","Text $F_1$","Img $F_1$","CE P","CE R","CE $F_1$","Wt P","Wt R","Wt $F_1$"],rows)
    ce, labs, _=matrices["B","concat_ce","complete"]
    weighted, _, _=matrices["B","concat_weighted","complete"]
    b_confusions=[[SHORT[lab], *ce[i].tolist(), *weighted[i].tolist()] for i,lab in enumerate(labs)]
    table("b_fusion_confusions","lrrrrr@{\\hspace{1.2em}}rrrrr",
          ["Reference","P","I","R","O","N","P","I","R","O","N"],b_confusions)
    rare=[r for r in classes if r["part"]=="B" and r["label"]=="affected_individuals" and r["split"]=="test"]
    save_csv(output/"affected_nine.csv",rare)
    rare_rows=[]
    for m in MODELS["B"]:
        vals=sorted((r for r in rare if r["model"]==m),key=lambda r:r["seed"])
        rare_rows.append([DISPLAY[m]]+[f"{v['correct']}/9 ({v['f1']:.3f})" for v in vals])
    table("b_rare","lrrr",["Model","Seed 0","Seed 1","Seed 2"],rare_rows)
    rows=[]
    for part in ("A","B"):
        for m in MODELS[part]:
            r=scores[part,m,"complete"]; seed=reps[part,m]
            mdata=meta[part,m,seed]
            time=r["training_seconds_mean"]
            time_str=f"{time:.3f}" if m=="majority" else f"{time:.2f} $\\pm$ {r['training_seconds_sd']:.2f}"
            rows.append([part,DISPLAY[m],f"{mdata['trainable_params']:,}",time_str,seed,mdata["best_epoch"]])
    table("fit_details","llrrrr",["Part","Model","Parameters","Fit time (s)","Median seed","Best epoch$^{*}$"],rows)
    rows=[]; comparison=[]
    for label,ma,mb,puba,pubb in [("Text CNN","text_cnn","text_cnn",.808,.704),
                                   ("Image","image","image",.833,.768),
                                   ("Text + image","concat_cnn","concat_ce",.844,.784)]:
        rawa=scores["A",ma,"complete"]["accuracy_mean"];rawb=scores["B",mb,"complete"]["accuracy_mean"]
        rows.append([label,*[f"{100*x:.1f}" for x in (puba,rawa,rawa-puba,pubb,rawb,rawb-pubb)]])
        comparison.extend(dict(part=p,study_model=m,literature_model=label,study_accuracy=r,
                               published_accuracy=l,delta_percentage_points=100*(r-l))
                          for p,m,r,l in (("A",ma,rawa,puba),("B",mb,rawb,pubb)))
    save_csv(output/"published_accuracy_comparison.csv",comparison)
    table("published","lrrrrrr",["Family","A pub.","A here","$\\Delta$ pp","B pub.","B here","$\\Delta$ pp"],rows)
    names=("Complete","Image off 25\\%","Image off 50\\%","Text off 25\\%","Text off 50\\%")
    rows=[]
    for cond, label in zip(CONDITIONS,names):
        rows.append([label]+[pm(scores["C",m,cond],"macro_f1") for m in MODELS["C"]])
    table("c_scores","lrrr",["Test condition","Simple","Gate","Gate + dropout"],rows)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results",type=Path,default=ROOT/"results")
    ap.add_argument("--data",type=Path,default=ROOT/"data/agreed")
    ap.add_argument("--figures",type=Path,default=ROOT/"report/figures")
    ap.add_argument("--run-id")
    args=ap.parse_args()
    out=args.results/"analysis"
    out.mkdir(exist_ok=True,parents=True);args.figures.mkdir(exist_ok=True,parents=True)
    ident=args.run_id or "metrics-"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
    with Run(ident,part="A/B/C",task="both",model="prediction-audit",seed=220,stage="evaluation",
             purpose="Verify predictions, calculate and bootstrap metrics, select cases, draw matrices and curves.",
             device="cpu",activity="evaluation",cache="Final predictions, histories and official agreed TSVs",
             run_dir=args.results/"runs") as run:
        tables=get_official(args.data)
        meta,reps,case_models=load_selection(args.results,out)
        data=evaluate_predictions(args.results,tables,meta,reps,out)
        summary,classes,pooled,per_class,cms,tests=data
        intervals(tables,meta,tests,out)
        branch_outcomes(tables,tests,meta,out)
        image_reuse_sensitivity(tables,tests,meta,args.data.parent/"agreed_image_sha256.json",out)
        records=select_cases(tables,tests,meta,reps,case_models)
        save_csv(out/"case_selection.csv",records)
        chart_matrices(cms,args.figures);chart_history(meta,reps,args.figures)
        report_tables(meta,reps,pooled,per_class,classes,cms,out,args.figures.parent/"tables")
        run.update(examples_processed=sum(row["n"] for row in summary))
    print(f"Verified {len(meta)} configurations and seed combinations; selected {len(records)} cases.")


if __name__=="__main__":
    main()
