"""Replay a held-out pair or score a supplied text and image with a saved classifier."""
import argparse
import json
from pathlib import Path

import torch

from dataset import load_features, load_task, tokenize
from models import Classifier, PART_MODELS
from train import ROOT, TASK, key_for


def raw_feature(path, weights_file):
    import hashlib
    from PIL import Image
    from torch import nn
    from torchvision.models import resnet18, ResNet18_Weights

    weights = ResNet18_Weights.IMAGENET1K_V1
    if weights_file is None:
        backbone = resnet18(weights=weights)
    else:
        expected = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
        if hashlib.sha256(weights_file.read_bytes()).hexdigest() != expected:
            raise ValueError("ResNet18 weights do not match the official ImageNet-1K V1 release.")
        backbone = resnet18(weights=None)
        backbone.load_state_dict(torch.load(weights_file,map_location="cpu",weights_only=True))
    backbone.fc = nn.Identity()
    backbone.eval()
    with Image.open(path) as image:
        pixels = weights.transforms()(image.convert("RGB"))
    return backbone(pixels.unsqueeze(0))


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--part",choices=tuple(TASK),required=True)
    p.add_argument("--model",help="Defaults to the family with highest mean validation score.")
    p.add_argument("--seed",type=int,choices=(0,1,2),help="Defaults to the median validation seed of the family.")
    p.add_argument("--data-root",type=Path,default=ROOT/"data")
    p.add_argument("--results",type=Path,default=ROOT/"results")
    p.add_argument("--text")
    image_args=p.add_mutually_exclusive_group()
    image_args.add_argument("--image-id",help="Use a cached feature by official image ID.")
    image_args.add_argument("--image",type=Path,help="Encode an original image with torchvision.")
    image_args.add_argument("--sample-id",help="Load both a stored tweet and its frozen image feature.")
    p.add_argument("--weights-file",type=Path,help="Local ResNet18 weights for --image. Defaults to the bundled data file.")
    args=p.parse_args()
    torch.set_num_threads(4)
    parts=json.loads((args.results/"selection.json").read_text())["parts"]
    if args.part not in parts:
        p.error(f"Part {args.part} was not trained in the selected results directory.")
    decision=parts[args.part]
    name=args.model or decision["selected_model"]
    if name not in PART_MODELS[args.part]:
        p.error(f"Unknown model for Part {args.part}.")
    family=decision["models"][name]
    if args.seed is not None and args.seed not in family["seeds"]:
        p.error(f"Available seeds for {name}: {family['seeds']}")
    seed=args.seed if args.seed is not None else family["median_seed"]
    key=key_for(args.part,name,seed)
    fit=json.loads((args.results/"fits"/(key+".json")).read_text(encoding="utf-8"))
    if args.sample_id and args.text:
        p.error("Choose a stored --sample-id or supply an explicit --text.")
    if args.sample_id:
        splits=load_task(args.data_root,TASK[args.part])
        matches=[r for rows in splits.values() for r in rows if r["image_id"]==args.sample_id]
        if len(matches)!=1:
            p.error(f"Sample ID is absent or ambiguous: {args.sample_id}")
        args.text=matches[0]["text"]
        args.image_id=matches[0]["image_id"]
    has_text=bool(args.text and args.text.strip())
    has_image=bool(args.image_id or args.image)
    if name=="majority":
        probs=torch.tensor(fit["training_class_prior"])
    else:
        if not has_text and not has_image:
            p.error("Provide text or an image.")
        if args.part!="C" and ((name!="image" and not has_text) or (name!="text_cnn" and not has_image)):
            p.error("This model requires its training modalities. Part C models support missing inputs.")
        vocab=json.loads((args.results/"configs"/(TASK[args.part]+"_vocab.json")).read_text(encoding="utf-8"))
        cfg=fit["config"]
        ids=[vocab.get(t,1) for t in tokenize(args.text or "")[:cfg["max_tokens"]]] or [1]
        tokens=torch.zeros(1,cfg["max_tokens"],dtype=torch.long)
        tokens[0,:len(ids)]=torch.tensor(ids)
        feature=torch.zeros(1,512)
        if name!="text_cnn" and args.image_id:
            index,features=load_features(args.data_root)
            if args.image_id not in index:
                p.error("No frozen embedding matches the supplied --image-id.")
            feature=torch.from_numpy(features[index[args.image_id]]).unsqueeze(0)
        elif name!="text_cnn" and args.image:
            bundled = args.data_root / "resnet18-f37072fd.pth"
            weights_file = args.weights_file or (bundled if bundled.is_file() else None)
            feature=raw_feature(args.image,weights_file)
        model=Classifier(args.part,name,len(vocab),len(fit["classes"]))
        ckpt=torch.load(args.results/"checkpoints"/(key+".pt"),map_location="cpu",weights_only=True)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        available=torch.tensor([[float(has_text),float(has_image)]])
        probs=model(tokens,torch.tensor([len(ids)]),feature,available).softmax(1)[0]
    print(json.dumps({"part":args.part,"model":name,"seed":seed,"prediction":fit["classes"][int(probs.argmax())],
                      "probabilities":dict(zip(fit["classes"],probs.tolist()))},indent=2))


if __name__=="__main__":
    main()
