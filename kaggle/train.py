import os, sys, csv, json, time, random, subprocess
from pathlib import Path

STUDENT_ID = "FA23-BCS-004"
SEED = 1187050726
TRAIN_FRAC, TEST_FRAC = 0.70, 0.20
FIRST_EPOCHS, FIRST_LR = 18, 0.01
RETRAIN_EPOCHS, RETRAIN_LR, EXTRA_TRAIN = 5, 0.0005, 30000

T0 = time.time()
JOB_DIR = Path("/tmp/job")
JOB_DIR.mkdir(parents=True, exist_ok=True)
OUT = Path("/kaggle/working")

import torch
print("GPU count:", torch.cuda.device_count(), flush=True)
for _i in range(torch.cuda.device_count()):
    print(f"GPU {_i}:", torch.cuda.get_device_name(_i), flush=True)


def scan(root="/kaggle/input"):
    found = []
    for dp, dn, fn in os.walk(root):
        if "images" in dn:
            dn.remove("images")
        found += [Path(dp) / f for f in fn]
    return found


FILES = scan()
print("Input files found:", len(FILES), flush=True)
for p in FILES:
    print("  ", p, flush=True)

FOOD = next(p.parent.parent for p in FILES if p.name == "classes.txt" and p.parent.name == "meta")
CKPT = next((p for p in FILES if p.name == "model.pt"), None)
print("Food-101 root:", FOOD, flush=True)
print("Checkpoint:", CKPT, flush=True)


def split(seed, food_dir, tr=0.70, te=0.20):
    meta = Path(food_dir) / "meta"
    classes = [l.strip() for l in open(meta / "classes.txt") if l.strip()]
    per = {c: [] for c in classes}
    for name in ("train.txt", "test.txt"):
        for l in open(meta / name):
            if l.strip():
                per[l.strip().split("/")[0]].append(l.strip())
    train, test, reserved = [], [], []
    for ci, c in enumerate(sorted(classes)):
        ids = sorted(per[c])
        random.Random(seed * 1000 + ci).shuffle(ids)
        a, b = round(len(ids) * tr), round(len(ids) * (tr + te))
        train += ids[:a]
        test += ids[a:b]
        reserved += ids[b:]
    return train, test, reserved


train_ids, test_ids, _ = split(SEED, FOOD, TRAIN_FRAC, TEST_FRAC)
print(f"train={len(train_ids)} test={len(test_ids)}", flush=True)
assert len(train_ids) == 70700 and len(test_ids) == 20200

CLASSES = sorted(l.strip() for l in open(FOOD / "meta" / "classes.txt") if l.strip())
C2I = {c: i for i, c in enumerate(CLASSES)}
assert len(CLASSES) == 101

retrain = CKPT is not None
old = {}
batch = None
if retrain:
    old = json.load(open(CKPT.parent / "metrics.json"))
    csvs = sorted(p for p in FILES if p.suffix == ".csv" and p.name != "seed.csv")
    cur = next((p for p in FILES if p.name == "current.txt"), None)
    if not csvs:
        raise RuntimeError("Retrain mode but no batch CSV found in the batches dataset")
    if cur is not None:
        want = cur.read_text().strip()
        batch = next(p for p in csvs if p.name == want)
    else:
        batch = csvs[-1]
    ids_b, y_b, skipped = [], [], 0
    with open(batch, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            iid, lab = r["image_id"].strip(), r["label"].strip()
            if lab in C2I and (FOOD / "images" / f"{iid}.jpg").exists():
                ids_b.append(iid)
                y_b.append(C2I[lab])
            else:
                skipped += 1
    print(f"MODE=retrain batch={batch.name} usable_rows={len(ids_b)} skipped={skipped}", flush=True)
    extra = random.Random().sample(train_ids, EXTRA_TRAIN)
    tr_ids = ids_b + extra
    tr_y = y_b + [C2I[i.split("/")[0]] for i in extra]
    epochs, lr, init = RETRAIN_EPOCHS, RETRAIN_LR, str(CKPT)
else:
    print("MODE=first (no checkpoint found)", flush=True)
    tr_ids = train_ids
    tr_y = [C2I[i.split("/")[0]] for i in train_ids]
    epochs, lr, init = FIRST_EPOCHS, FIRST_LR, None

job = {
    "food": str(FOOD), "classes": CLASSES,
    "train_ids": tr_ids, "train_y": tr_y,
    "test_ids": test_ids, "test_y": [C2I[i.split("/")[0]] for i in test_ids],
    "epochs": epochs, "lr": lr, "init": init,
    "out_model": str(OUT / "model.pt"),
}
json.dump(job, open(JOB_DIR / "job.json", "w"))
print(f"training images per epoch: {len(tr_ids)}  epochs: {epochs}  lr: {lr}", flush=True)

DDP_SRC = r'''
import os, sys, json, time, math
from pathlib import Path
import numpy as np
import torch, torch.nn as nn
import torch.distributed as dist, torch.multiprocessing as mp
from multiprocessing import Pool
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models import resnet50, ResNet50_Weights
from torchvision.ops import roi_align

JOB = json.load(open("/tmp/job/job.json"))
S = 256
GLOBAL_BS = 128
WORKERS = 2
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
CACHE = Path("/tmp/cache")
CACHE.mkdir(exist_ok=True)
IMG_DIR = Path(JOB["food"]) / "images"
NCLS = len(JOB["classes"])
_tf = transforms.Compose([transforms.Resize(S), transforms.CenterCrop(S)])


def _work(a):
    path, n, i, rel = a
    arr = np.asarray(_tf(Image.open(IMG_DIR / f"{rel}.jpg").convert("RGB")), dtype=np.uint8)
    mm = np.memmap(path, dtype=np.uint8, mode="r+", shape=(n, S, S, 3))
    mm[i] = arr
    mm.flush()
    return i


def build(name, ids, ys):
    n = len(ids)
    path = str(CACHE / f"{name}_x.u8")
    np.memmap(path, dtype=np.uint8, mode="w+", shape=(n, S, S, 3)).flush()
    np.save(CACHE / f"{name}_y.npy", np.array(ys, dtype=np.int64))
    t0 = time.time()
    with Pool(4) as p:
        for k, _ in enumerate(p.imap_unordered(_work, [(path, n, i, r) for i, r in enumerate(ids)], chunksize=64), 1):
            if k % 5000 == 0 or k == n:
                print(f"cache {name}: {k}/{n}  {time.time()-t0:.0f}s", flush=True)


class BatchDS(Dataset):
    def __init__(self, x_path, y, n, batches):
        self.x_path, self.y, self.n, self.batches = x_path, y, n, batches
        self.mm = None
    def __len__(self):
        return len(self.batches)
    def __getitem__(self, i):
        if self.mm is None:
            self.mm = np.memmap(self.x_path, dtype=np.uint8, mode="r", shape=(self.n, S, S, 3))
        idx = np.sort(self.batches[i])
        return torch.from_numpy(self.mm[idx]), torch.from_numpy(self.y[idx])


def norm(x):
    m = torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1)
    s = torch.tensor(STD, device=x.device).view(1, 3, 1, 1)
    return (x / 255.0 - m) / s


def train_aug(xb):
    x = xb.permute(0, 3, 1, 2).float()
    B, dev = x.size(0), x.device
    area = S * S * (0.25 + 0.75 * torch.rand(B, device=dev))
    r = torch.exp((torch.rand(B, device=dev) * 2 - 1) * math.log(4 / 3))
    w = torch.sqrt(area * r).clamp(max=S)
    h = torch.sqrt(area / r).clamp(max=S)
    x0 = torch.rand(B, device=dev) * (S - w)
    y0 = torch.rand(B, device=dev) * (S - h)
    boxes = torch.stack([torch.arange(B, device=dev, dtype=torch.float), x0, y0, x0 + w, y0 + h], 1)
    out = roi_align(x, boxes, (224, 224), spatial_scale=1.0, sampling_ratio=2, aligned=True)
    flip = torch.rand(B, device=dev) < 0.5
    out = torch.where(flip.view(-1, 1, 1, 1), out.flip(3), out)
    return norm(out).contiguous(memory_format=torch.channels_last)


def test_aug(xb):
    x = xb.permute(0, 3, 1, 2)[:, :, 16:240, 16:240].float()
    return norm(x).contiguous(memory_format=torch.channels_last)


def sync_all(rank):
    torch.cuda.synchronize(rank)
    if dist.get_world_size() > 1:
        dist.barrier()


def evaluate(model, rank, world):
    y_all = np.load(CACHE / "test_y.npy")
    n = len(y_all)
    mm = np.memmap(CACHE / "test_x.u8", dtype=np.uint8, mode="r", shape=(n, S, S, 3))
    idx = np.arange(rank, n, world)
    model.eval()
    correct = torch.zeros(1, device=f"cuda:{rank}")
    total = torch.zeros(1, device=f"cuda:{rank}")
    with torch.no_grad():
        for a in range(0, len(idx), 250):
            b = idx[a:a + 250]
            x = torch.from_numpy(mm[b]).cuda(rank, non_blocking=True)
            y = torch.from_numpy(y_all[b]).cuda(rank, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                pred = model(test_aug(x)).argmax(1)
            correct += (pred == y).sum()
            total += y.numel()
    dist.all_reduce(correct)
    dist.all_reduce(total)
    return (correct / total).item()


def worker(rank, world):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29533"
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world, device_id=torch.device(f"cuda:{rank}"))
    torch.manual_seed(1187050726 + rank)
    torch.backends.cudnn.benchmark = True
    is0 = rank == 0
    epochs, lr = JOB["epochs"], JOB["lr"]
    y = np.load(CACHE / "train_y.npy")
    n = len(y)
    pb = GLOBAL_BS // world
    steps = n // GLOBAL_BS

    if JOB["init"]:
        net = resnet50(weights=None)
        net.fc = nn.Linear(2048, NCLS)
        net.load_state_dict(torch.load(JOB["init"], map_location="cpu"))
    else:
        net = resnet50(weights=ResNet50_Weights.DEFAULT)
        net.fc = nn.Linear(2048, NCLS)
    net = net.cuda(rank).to(memory_format=torch.channels_last)
    model = nn.parallel.DistributedDataParallel(net, device_ids=[rank]) if world > 1 else net
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=1e-4, nesterov=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda")
    crit = nn.CrossEntropyLoss()

    epoch_times = []
    sync_all(rank)
    t_all = time.time()
    for ep in range(1, epochs + 1):
        perm = np.random.RandomState(1187050726 + ep).permutation(n)[:steps * GLOBAL_BS].reshape(steps, GLOBAL_BS)
        batches = perm[:, rank * pb:(rank + 1) * pb]
        loader = DataLoader(BatchDS(CACHE / "train_x.u8", y, n, batches), batch_size=None,
                            shuffle=False, num_workers=WORKERS, pin_memory=True, prefetch_factor=4)
        model.train()
        sync_all(rank)
        t0 = time.time()
        for i, (xb, yb) in enumerate(loader, 1):
            xb = xb.cuda(rank, non_blocking=True)
            yb = yb.cuda(rank, non_blocking=True)
            x = train_aug(xb)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                outp = model(x)
            loss = crit(outp.float(), yb)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            if is0 and (i == 1 or i % 50 == 0):
                print(f"epoch {ep}/{epochs} step {i}/{steps} loss {loss.item():.3f} "
                      f"{i*GLOBAL_BS/(time.time()-t0):.0f} img/s", flush=True)
        sync_all(rank)
        dt = time.time() - t0
        epoch_times.append(dt)
        sched.step()
        if is0:
            print(f"==> epoch {ep} done in {dt:.1f}s", flush=True)
    train_seconds = time.time() - t_all
    if is0:
        torch.save(net.state_dict(), JOB["out_model"])
        print("model saved", flush=True)

    acc = evaluate(model, rank, world)
    if is0:
        print(f"TEST TOP-1 ACCURACY: {acc:.4f}", flush=True)
        json.dump({"accuracy": round(acc, 4), "train_seconds": round(train_seconds, 1),
                   "epoch_times": [round(t, 1) for t in epoch_times], "gpus": world},
                  open("/tmp/job/result.json", "w"))
    dist.destroy_process_group()


if __name__ == "__main__":
    t = time.time()
    build("train", JOB["train_ids"], JOB["train_y"])
    build("test", JOB["test_ids"], JOB["test_y"])
    print(f"caches ready in {time.time()-t:.0f}s", flush=True)
    world = torch.cuda.device_count()
    print("GPU count:", world, flush=True)
    mp.spawn(worker, args=(world,), nprocs=world)
'''

(JOB_DIR / "ddp.py").write_text(DDP_SRC)
proc = subprocess.Popen([sys.executable, "-u", str(JOB_DIR / "ddp.py")],
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in proc.stdout:
    print(line, end="", flush=True)
if proc.wait() != 0:
    raise RuntimeError("training subprocess failed")

res = json.load(open(JOB_DIR / "result.json"))
total_min = (time.time() - T0) / 60

if retrain:
    m = dict(old)
    m["accuracy"] = res["accuracy"]
    m["trained_on_batch"] = batch.stem
    m["student_id"] = STUDENT_ID
    m["retrain"] = {
        "batch": batch.name, "batch_rows": len(ids_b), "extra_train_images": EXTRA_TRAIN,
        "epochs": RETRAIN_EPOCHS, "gpus": res["gpus"],
        "train_minutes": round(res["train_seconds"] / 60, 2),
        "total_minutes_incl_eval": round(total_min, 2),
        "previous_accuracy": old.get("accuracy"),
    }
else:
    m = {
        "accuracy": res["accuracy"], "model_version": "build-0", "trained_on_batch": "none",
        "gpus": res["gpus"], "train_minutes": round(res["train_seconds"] / 60, 1),
        "student_id": STUDENT_ID, "epochs": FIRST_EPOCHS,
    }
json.dump(m, open(OUT / "metrics.json", "w"), indent=2)
json.dump(CLASSES, open(OUT / "classes.json", "w"))
print(json.dumps(m, indent=2), flush=True)
print(f"TOTAL KERNEL MINUTES: {total_min:.1f}", flush=True)