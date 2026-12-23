"""Refine only the three drivable decoder blocks. The shared and lane paths stay frozen."""
import hashlib
import json
import random
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import yaml

from train_assignment_5 import REPO_ROOT, records, road_pair, loss
from evaluate_assignment_5 import confusion, segmentation
from twodups.modules.m3_segmentation.twin import build, CONFIG
from twodups.utils.config import load

EPOCHS = 6
SEED = 5026


def dataset(split):
    rows = []
    for item in records(split):
        rgb, mask = road_pair(item)
        rows.append((cv2.resize(rgb, (640,360), interpolation=cv2.INTER_AREA),mask))
    return rows


def batch(items):
    x = torch.as_tensor(np.stack([v[0] for v in items]),device="cuda").permute(0,3,1,2)
    return F.pad(x.float(), (0,0,12,12), value=114.) / 255.


def logits(net,x):
    features, p1, p2 = net.encoder(x)
    f = net.conv_caam(net.caam(features))
    out = net.out_da(net.up_2_da(net.up_1_da(f,p2),p1))
    return (out[:,1]-out[:,0])[:,12:372]


@torch.no_grad()
def evaluate(net,data):
    counts = np.zeros(4,np.int64)
    for i in range(0,len(data),4):
        items = data[i:i+4]
        out = logits(net,batch(items))
        masks = F.interpolate(out[:,None],scale_factor=2,mode="nearest")[:,0] >= 0
        counts += confusion(masks.cpu().numpy(),np.stack([v[1] for v in items]))
    return segmentation(counts)


def main():
    cv2.setNumThreads(1)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.backends.cudnn.benchmark = False
    cfg = load(REPO_ROOT/CONFIG)
    folder = REPO_ROOT/cfg["root"]/"large-road"
    folder.mkdir(exist_ok=False)
    net = build(cfg,"large").eval().cuda().requires_grad_(False)
    for layer in (net.up_1_da,net.up_2_da,net.out_da):
        layer.requires_grad_(True)
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params,lr=5e-5,weight_decay=.01)
    train,valid = dataset("train"),dataset("val")
    baseline = evaluate(net,valid)
    sample = batch(valid[:1])
    with torch.no_grad():
        lane = net(sample)[1].clone()
    history = []
    best = -1.
    path = folder/"road.pt"
    for epoch in range(1,EPOCHS+1):
        random.shuffle(train)
        losses = []
        for i in range(0,len(train),4):
            items = train[i:i+4]
            x = batch(items)
            y = torch.as_tensor(np.stack([v[1] for v in items]),device="cuda").float()
            y = F.interpolate(y[:,None], (360,640),mode="nearest")[:,0]
            if random.random() < .5:
                x,y = x.flip(-1),y.flip(-1)
            opt.zero_grad(set_to_none=True)
            error = loss(logits(net,x),y,1.)
            error.backward()
            torch.nn.utils.clip_grad_norm_(params,5.)
            opt.step()
            losses.append(float(error.detach()))
        metric = evaluate(net,valid)
        history.append(dict(epoch=epoch,loss=float(np.mean(losses)),val=metric))
        if metric["road_iou"] > best:
            best = metric["road_iou"]
            selected = epoch
            torch.save(net.state_dict(),path)
        print(epoch,metric["road_iou"],flush=True)
    # Require at least half a percentage point on validation before replacing the release.
    use = best >= baseline["road_iou"]+.005
    test = dataset("test")
    net.load_state_dict(build(cfg,"large").state_dict())
    original = evaluate(net,test)
    net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    with torch.no_grad():
        assert torch.equal(lane,net(sample)[1])
    tuned = evaluate(net,test)
    meta = dict(epoch=selected,prefer_tuned=use,seed=SEED,encoder=cfg["variants"]["large"]["sha256"],
                path=str(path.relative_to(REPO_ROOT)),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (folder/"road.yaml").write_text(yaml.safe_dump(meta))
    result = dict(**meta,trainable=sum(p.numel() for p in params),history=history,
                  val_original=baseline,test_original=original,test_tuned=tuned)
    (folder/"training.json").write_text(json.dumps(result,indent=2))
    print(baseline["road_iou"],best,use,original["road_iou"],tuned["road_iou"])


if __name__ == "__main__":
    main()
