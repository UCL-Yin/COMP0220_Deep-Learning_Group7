"""Fit on train, lock choices on validation, then generate the final held-out predictions."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import time
from types import SimpleNamespace

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch.nn import functional as F

from dataset import LABELS, encode_text, load_features, load_task
from energy import Run
from models import Classifier, PART_MODELS


ROOT = Path(__file__).resolve().parent
TASK = {"A": "binary", "B": "five", "C": "binary"}
CONDITIONS = ("complete", "image25", "image50", "text25", "text50")
SEEDS = (0, 1, 2)
CONFIG = {"embedding_dim": 128, "max_tokens": 64, "min_freq": 2, "max_vocab": 20000,
          "image_dim": 512, "branch_dim": 96, "head_hidden": 64, "head_dropout": .2,
          "batch_size": 64, "learning_rate": .001, "optimizer": "Adam", "max_epochs": 20,
          "patience": 3, "grad_clip": 5.0, "train_drop_text": .2, "train_drop_image": .2,
          "C_selection": "equal mean of all five validation-condition macro-F1 scores"}


def key_for(part, model, seed):
    return f"{part}__{model}__{seed}"


def job_id(out, stem):
    """Keep prior attempts in the energy ledger when an interrupted experiment is resumed."""
    path = out / "runs"
    attempt, name = 1, stem
    while (path / (name + ".json")).exists():
        attempt += 1
        name = f"{stem}-attempt{attempt}"
    return name


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                   encoding="utf-8")
    tmp.replace(path)


def fixed_masks(rows, split):
    """Nested sets, independent of class and model. Same selected rows for text/image."""
    count = len(rows)
    ranks = sorted(range(count), key=lambda i: hashlib.sha256(
        f"CrisisMMD-C1-mask-v1|{split}|{rows[i]['image_id']}".encode()).digest())
    result = {"complete": torch.ones(count, 2)}
    for pct in (25, 50):
        size = (count * pct + 50) // 100
        for column, modality in enumerate(("text", "image")):
            mask = torch.ones(count, 2)
            mask[ranks[:size], column] = 0
            result[f"{modality}{pct}"] = mask
    return result


def save_masks(path, rows, masks):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["image_id", "tweet_id", "condition", "text_available", "image_available"])
        for cond in CONDITIONS:
            for row, (t, v) in zip(rows, masks[cond].int().tolist(), strict=True):
                writer.writerow([row["image_id"], row["tweet_id"], cond, t, v])


def pack_split(rows, ids, lengths, index, features, classes):
    image_index = np.fromiter((index[str(r["image_id"])] for r in rows), dtype=np.int64)
    labels = np.fromiter((classes.index(r["label"]) for r in rows), dtype=np.int64)
    return SimpleNamespace(rows=rows, tokens=torch.from_numpy(ids),
                           lengths=torch.from_numpy(lengths), features=torch.from_numpy(features[image_index]),
                           labels=torch.from_numpy(labels))


def dataset_for(task, args, index, features):
    with Run(job_id(args.out, "inputs-" + task), part="A/C" if task=="binary" else "B", task=task,
             model="agreed-inputs", seed=None, stage="development", activity="features", device="cpu",
             purpose="Read split TSVs; fit train vocabulary; align frozen vision features",
             cache="Shared ResNet18 cache; optional token cache", run_dir=args.out/"runs") as run:
        rows = load_task(args.data_root, task)
        classes = list(LABELS[task])
        vocab, text = encode_text(rows, cache_dir=args.cache, max_length=CONFIG["max_tokens"],
                                  min_freq=CONFIG["min_freq"], max_vocab=CONFIG["max_vocab"])
        write_json(args.out/"configs"/(task+"_vocab.json"), vocab)
        packed = {s: pack_split(records, *text[s], index, features, classes)
                  for s, records in rows.items()}
        masks = {s: fixed_masks(rows[s], s) for s in ("dev", "test")}
        if task=="binary":
            for split in ("dev","test"):
                save_masks(args.out/"masks"/(split+".csv"), rows[split], masks[split])
        run.update(n_train=len(rows["train"]), examples_processed=sum(map(len, rows.values())))
    return SimpleNamespace(packed=packed, vocab_size=len(vocab), classes=classes, masks=masks)


def scores(truth, probs, classes):
    n = len(classes)
    cm = np.bincount(np.asarray(truth) * n + probs.argmax(1), minlength=n*n).reshape(n, n)
    diag = cm.diagonal()
    rows, cols = cm.sum(1), cm.sum(0)
    def divide(a, b):
        return np.divide(a, b, out=np.zeros(n), where=b>0)
    precision, recall, f1 = divide(diag, cols), divide(diag, rows), divide(2*diag, rows+cols)
    return {"macro_f1":float(f1.mean()), "weighted_f1":float(f1 @ rows / rows.sum()),
            "accuracy":float(diag.sum() / rows.sum()), "confusion":cm.tolist(),
            "per_class":{label:{"precision":float(precision[i]), "recall":float(recall[i]),
                                "f1":float(f1[i]), "support":int(rows[i]), "correct":int(diag[i])}
                         for i, label in enumerate(classes)}}


@torch.inference_mode()
def infer(model, packed, masks, device):
    model.eval()
    result = {c:[] for c in masks}
    for start in range(0, len(packed.rows), 128):
        batch = slice(start, start+128)
        t, v = model.encode(packed.tokens[batch].to(device), packed.lengths[batch], packed.features[batch].to(device))
        for condition, mask in masks.items():
            p = model.classify(t, v, mask[batch].to(device)).softmax(1)
            result[condition].append(p.cpu().numpy())
    return {condition:np.concatenate(parts) for condition,parts in result.items()}


def active_masks(data, part, split):
    return {c:data.masks[split][c] for c in (CONDITIONS if part=="C" else ("complete",))}


def configure(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


def train_epoch(model, packed, optimizer, weights, device, order_gen, mask_gen):
    model.train()
    total = torch.zeros(2, device=device)
    order = torch.randperm(len(packed.rows), generator=order_gen)
    for ix in order.split(CONFIG["batch_size"]):
        target = packed.labels[ix].to(device)
        mask = torch.ones(len(ix), 2)
        if model.name=="gate_dropout":
            draws = torch.rand(len(ix), generator=mask_gen)
            mask[draws < CONFIG["train_drop_text"], 0] = 0
            mask[(draws>=CONFIG["train_drop_text"]) &
                 (draws<CONFIG["train_drop_text"]+CONFIG["train_drop_image"]), 1] = 0
        logits = model(packed.tokens[ix].to(device), packed.lengths[ix], packed.features[ix].to(device),
                       mask.to(device))
        numerator = F.cross_entropy(logits, target, weight=weights, reduction="sum")
        denom = weights[target].sum()
        optimizer.zero_grad(set_to_none=True)
        (numerator / denom).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), CONFIG["grad_clip"])
        optimizer.step()
        total += torch.stack((numerator.detach(), denom))
    return float((total[0]/total[1]).item())


def fit(args, data, part, name, seed):
    key = key_for(part, name, seed)
    fit_path = args.out / "fits" / (key + ".json")
    checkpoint = args.out / "checkpoints" / (key + ".pt")
    if fit_path.exists():
        ref = json.loads(fit_path.read_text(encoding="utf-8"))
        if name != "majority" and (not checkpoint.exists() or
                hashlib.sha256(checkpoint.read_bytes()).hexdigest() != ref["checkpoint_sha256"]):
            raise ValueError(f"Incomplete or modified committed fit {key}. Use a fresh output directory.")
        return ref
    train = data.packed["train"]
    dev = data.packed["dev"]
    dev_masks = active_masks(data, part, "dev")
    cfg = dict(CONFIG, part=part, model=name, seed=seed, classes=data.classes, vocab_size=data.vocab_size,
               criterion="inverse-square-root frequency weighted CE" if name=="concat_weighted" else
               ("majority class of training labels" if name=="majority" else "cross-entropy"))
    configure(seed)
    with Run(job_id(args.out, "fit-"+key), part=part, task=TASK[part], model=name, seed=seed,
             stage="part_c" if part=="C" else "final_training", activity="training", device="cpu" if name=="majority" else args.device,
             purpose="Fit on training examples and select checkpoint by validation macro-F1",
             n_train=len(train.rows), batch_size=CONFIG["batch_size"], cache="Shared frozen features and train-only vocabulary",
             run_dir=args.out/"runs", config=cfg) as run:
        begin=time.perf_counter()
        with run.fixed():
            counts = train.labels.bincount(minlength=len(data.classes)).float()
            history = []
            best, best_epoch, param_count = -1., 0, 0
            prior = (counts/counts.sum()).tolist()
            weights = torch.ones(len(data.classes))
            if name=="concat_weighted":
                weights=counts.rsqrt()
                weights /= weights.mean()
            cfg["class_weights"] = weights.tolist()
            if name!="majority":
                model = Classifier(part, name, data.vocab_size, len(data.classes)).to(args.device)
                param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
                optimizer = torch.optim.Adam(model.parameters(),lr=CONFIG["learning_rate"])
                weights = weights.to(args.device)
                order_gen = torch.Generator().manual_seed(39117+seed)
                mask_gen = torch.Generator().manual_seed(63581+seed)
        if name=="majority":
            vp = np.tile(prior, (len(dev.rows),1))
            best=scores(dev.labels.numpy(),vp,data.classes)["macro_f1"]
        else:
            best_weights = None
            for epoch in range(1,CONFIG["max_epochs"]+1):
                loss = train_epoch(model,train,optimizer,weights,args.device,order_gen,mask_gen)
                preds = infer(model,dev,dev_masks,args.device)
                by_condition = {c:scores(dev.labels.numpy(),p,data.classes)["macro_f1"] for c,p in preds.items()}
                value = float(np.mean(list(by_condition.values())))
                history.append({"epoch":epoch,"train_loss":loss,"val_macro_f1":value,"val_by_condition":by_condition})
                if value > best + 1e-12:
                    best, best_epoch = value, epoch
                    best_weights = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
                run.update(epochs=epoch, examples_processed=epoch*len(train.rows), val_f1=best,
                           selected_epoch=best_epoch, trainable_params=param_count)
                if epoch-best_epoch >= CONFIG["patience"]:
                    run.update(status="early-stopped")
                    break
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            tmp=checkpoint.with_suffix(".partial")
            torch.save(dict(config=cfg, state_dict=best_weights, best_epoch=best_epoch), tmp)
            tmp.replace(checkpoint)
        elapsed=time.perf_counter()-begin
        run.update(val_f1=best, selected_epoch=best_epoch, trainable_params=param_count, training_seconds=elapsed)
    values = dict(part=part,model=name,seed=seed,classes=data.classes,config=cfg,trainable_params=param_count,
                  training_seconds=elapsed,best_epoch=best_epoch,epochs_completed=len(history),
                  validation_macro_f1=best,history=history)
    if name=="majority":
        values["training_class_prior"] = prior
    else:
        values["checkpoint_sha256"] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    write_json(fit_path,values)
    print(f"{key}: dev {best:.4f}, epoch {best_epoch}, {elapsed:.1f} s",flush=True)
    return values


def lock_choices(fits):
    lock = {"selection_rule":"Median validation macro-F1; seed breaks ties. Family chosen by mean validation macro-F1.",
            "validation_definition":{"A":"complete","B":"complete","C":CONFIG["C_selection"]}, "parts":{}}
    for part in dict.fromkeys(f["part"] for f in fits):
        candidates = [f for f in fits if f["part"]==part]
        families = {}
        for name in dict.fromkeys(f["model"] for f in candidates):
            matched = sorted((f for f in candidates if f["model"]==name),
                             key=lambda f:(f["validation_macro_f1"],f["seed"]))
            families[name] = {"median_seed":matched[len(matched)//2]["seed"],
                              "mean_validation_macro_f1":float(np.mean([f["validation_macro_f1"] for f in matched])),
                              "seeds":[f["seed"] for f in matched]}
        chosen = min(families,key=lambda n:(-families[n]["mean_validation_macro_f1"],n))
        lock["parts"][part] = {"selected_model":chosen, "models":families}
    return lock


def final_evaluation(args,data,record):
    part, name, seed = record["part"], record["model"], record["seed"]
    key = key_for(part,name,seed)
    metrics_path = args.out / "metrics" / (key+".json")
    pred_path = args.out / "predictions" / (key+".csv")
    if metrics_path.exists() and pred_path.exists():
        old = json.loads(metrics_path.read_text(encoding="utf-8"))
        if old.get("checkpoint_sha256") == record.get("checkpoint_sha256") and (
                hashlib.sha256(pred_path.read_bytes()).hexdigest()==old["predictions_sha256"]):
            return
        raise ValueError(f"Output checksum mismatch for {key}. Use a fresh output directory.")
    with Run(job_id(args.out,"eval-"+key),part=part,task=TASK[part],model=name,seed=seed,
             stage="part_c" if part=="C" else "evaluation",activity="evaluation",device="cpu" if name=="majority" else args.device,
             purpose="Evaluate locked checkpoint; preserve item probabilities under each prespecified mask",
             n_train=len(data.packed["train"].rows),batch_size=128,cache="Validation-selected checkpoint and frozen features",
             run_dir=args.out/"runs") as run:
        if name!="majority":
            with run.fixed():
                model = Classifier(part,name,data.vocab_size,len(data.classes)).to(args.device)
                ckpt = torch.load(args.out/"checkpoints"/(key+".pt"),map_location=args.device,weights_only=True)
                model.load_state_dict(ckpt["state_dict"])
        pred_path.parent.mkdir(parents=True,exist_ok=True)
        columns=["split","condition","image_id","tweet_id","event","label","pred","confidence",
                 "text_available","image_available"]+["p_"+c for c in data.classes]
        summaries={}
        n=0
        temp=pred_path.with_suffix(".partial")
        with temp.open("w",encoding="utf-8",newline="") as file:
            writer = csv.writer(file)
            writer.writerow(columns)
            for split in ("dev","test"):
                val=data.packed[split]
                masks=active_masks(data,part,split)
                if name=="majority":
                    preds={"complete":np.tile(record["training_class_prior"],(len(val.rows),1))}
                else:
                    preds=infer(model,val,masks,args.device)
                summaries[split]={}
                for cond,p in preds.items():
                    if not np.isfinite(p).all() or not np.allclose(p.sum(1),1.,atol=1e-6):
                        raise ValueError(f"Invalid probabilities for {key}/{split}/{cond}")
                    summaries[split][cond]=scores(val.labels.numpy(),p,data.classes)
                    for r,prob,avail in zip(val.rows,p,masks[cond].int().tolist(),strict=True):
                        cls=int(prob.argmax())
                        writer.writerow([split,cond,r["image_id"],r["tweet_id"],r["event"],r["label"],
                                         data.classes[cls],format(float(prob[cls]),".9g"),*avail,
                                         *(format(float(v),".9g") for v in prob)])
                    n+=len(val.rows)
        temp.replace(pred_path)
        final_dev=float(np.mean([v["macro_f1"] for v in summaries["dev"].values()]))
        if abs(final_dev-record["validation_macro_f1"])>1e-8:
            raise ValueError(f"Validation replay mismatch for {key}: {final_dev}")
        run.update(examples_processed=n,val_f1=final_dev,test_f1=summaries["test"]["complete"]["macro_f1"])
        write_json(metrics_path,dict(record,scores=summaries,predictions_sha256=hashlib.sha256(pred_path.read_bytes()).hexdigest()))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root",type=Path,default=ROOT/"data")
    parser.add_argument("--out",type=Path,default=ROOT/"results")
    parser.add_argument("--cache",type=Path,help="Optional directory for encoded tokens")
    parser.add_argument("--device",choices=("auto","cpu","cuda"),default="auto")
    parser.add_argument("--parts",nargs="+",choices=tuple(PART_MODELS),default=list(PART_MODELS))
    parser.add_argument("--threads",type=int,default=4)
    args=parser.parse_args()
    if args.threads < 1 or len(set(args.parts))!=len(args.parts):
        parser.error("Use positive thread count and unique parts.")
    if args.device=="auto":
        args.device="cuda" if torch.cuda.is_available() else "cpu"
    if args.device=="cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch installation.")
    args.cache=args.cache or args.out.parent/".cache"/"tokens"
    args.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(args.threads)
    config_path=args.out/"configs"/"experiment.json"
    manifest={"config":CONFIG,"parts":args.parts,"part_models":{p:list(PART_MODELS[p]) for p in args.parts},
              "seeds":list(SEEDS),"device":args.device,"threads":args.threads,
              "torch":str(torch.__version__),"numpy":str(np.__version__),
              "masks":"SHA256(rank by split and image_id), half-up counts; shared, nested and label-independent",
              "trainable_head":"MLP linear to 64, GELU, dropout 0.2, linear to classes",
              "hypothesis_C":"Training the gate with exclusive whole-modality dropout improves mean macro-F1 on the four incomplete conditions relative to the otherwise identical ordinary gate."}
    # Refuse to blend runs using different data, software, hardware settings or protocols.
    manifest["inputs"] = {p.relative_to(args.data_root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in sorted(args.data_root.rglob("*")) if p.is_file() and p.suffix in {".npz",".tsv"}
                          and ".cache" not in p.parts}
    if config_path.exists():
        old=json.loads(config_path.read_text(encoding="utf-8"))
        old["inputs"] = {name.replace("\\", "/"): value for name, value in old["inputs"].items()}
        if manifest!=old:
            raise ValueError("Existing output belongs to a different protocol. Select a new --out directory.")
    else:
        write_json(config_path,manifest)
    index,features=load_features(args.data_root)
    if features.ndim!=2 or features.shape[1]!=512 or not np.isfinite(features).all():
        raise ValueError("Expected finite frozen ResNet18 vectors of width 512.")
    datasets={task:dataset_for(task,args,index,features) for task in dict.fromkeys(TASK[p] for p in args.parts)}
    fits=[]
    for part in args.parts:
        for name in PART_MODELS[part]:
            for seed in ((0,) if name=="majority" else SEEDS):
                fits.append(fit(args,datasets[TASK[part]],part,name,seed))
    # No test labels, test probabilities or test scores enter the lock file.
    selection=lock_choices(fits)
    write_json(args.out/"selection.json",selection)
    print("Validation model and median-seed selection locked. Starting held-out evaluation.",flush=True)
    for record in fits:
        final_evaluation(args,datasets[TASK[record["part"]]],record)
    print(f"Wrote {len(fits)} complete comparisons to {args.out}.",flush=True)


if __name__=="__main__":
    main()
