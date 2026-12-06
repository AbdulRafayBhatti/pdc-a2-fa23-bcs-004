import os, sys, json, time, math, argparse
from pathlib import Path
import numpy as np
import torch, torch.nn as nn
import torch.distributed as dist, torch.multiprocessing as mp
from torch.utils.data import Dataset, DataLoader
from torchvision.models import resnet50, ResNet50_Weights
from torchvision.ops import roi_align

STUDENT_ID = "FA23-BCS-004"
SEED = 1187050726
WORK = Path("/kaggle/working")
CACHE = Path("/tmp/cache")
DATA_ROOT = Path("/kaggle/input/datasets/dansbecker/food-101/food-101/food-101")
S = 256
EPOCHS = 18
GLOBAL_BS = 128
LR = 0.01
WORKERS = 2          # per GPU process (4 CPU cores total)
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
CLASSES = sorted(l.strip() for l in open(DATA_ROOT / "meta" / "classes.txt") if l.strip())


class BatchDS(Dataset):
    """Each item is one whole batch of raw uint8 images read from the cache."""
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


def evaluate(model, rank, world, limit=None):
    y_all = np.load(CACHE / "test_y.npy")
    n = len(y_all)
    mm = np.memmap(CACHE / "test_x.u8", dtype=np.uint8, mode="r", shape=(n, S, S, 3))
    idx = np.arange(rank, n if not limit else limit, world)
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
    dist.all_reduce(correct); dist.all_reduce(total)
    return (correct / total).item()


def worker(rank, world, mode):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29533"
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world, device_id=torch.device(f"cuda:{rank}"))
    torch.manual_seed(SEED + rank)
    torch.backends.cudnn.benchmark = True
    is0 = rank == 0
    smoke, epoch_bench = mode == "smoke", mode == "epoch"
    epochs = 1 if (smoke or epoch_bench) else EPOCHS
    max_steps = 30 if smoke else None
    out = WORK if mode == "train" else WORK / mode
    if is0: out.mkdir(exist_ok=True)

    y = np.load(CACHE / "train_y.npy")
    n = len(y)
    pb = GLOBAL_BS // world
    steps = n // GLOBAL_BS

    net = resnet50(weights=ResNet50_Weights.DEFAULT)
    net.fc = nn.Linear(2048, len(CLASSES))
    net = net.cuda(rank).to(memory_format=torch.channels_last)
    model = nn.parallel.DistributedDataParallel(net, device_ids=[rank]) if world > 1 else net
    opt = torch.optim.SGD(model.parameters(), lr=LR, momentum=0.9, weight_decay=1e-4, nesterov=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda")
    crit = nn.CrossEntropyLoss()

    epoch_times = []
    sync_all(rank)
    t_all = time.time()
    for ep in range(1, epochs + 1):
        perm = np.random.RandomState(SEED + ep).permutation(n)[:steps * GLOBAL_BS].reshape(steps, GLOBAL_BS)
        batches = perm[:, rank * pb:(rank + 1) * pb]
        loader = DataLoader(BatchDS(CACHE / "train_x.u8", y, n, batches), batch_size=None,
                            shuffle=False, num_workers=WORKERS, pin_memory=True, prefetch_factor=4)
        model.train()
        sync_all(rank)
        t0 = time.time()
        for i, (xb, yb) in enumerate(loader, 1):
            xb = xb.cuda(rank, non_blocking=True); yb = yb.cuda(rank, non_blocking=True)
            x = train_aug(xb)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                outp = model(x)
            loss = crit(outp.float(), yb)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
            if is0 and (i == 1 or i % 100 == 0):
                print(f"epoch {ep}/{epochs} step {i}/{steps} loss {loss.item():.3f} "
                      f"{i*GLOBAL_BS/(time.time()-t0):.0f} img/s", flush=True)
            if max_steps and i >= max_steps:
                break
        sync_all(rank)
        dt = time.time() - t0
        epoch_times.append(dt)
        sched.step()
        if is0:
            print(f"==> epoch {ep} done in {dt:.1f}s", flush=True)
            if not epoch_bench:
                torch.save(net.state_dict(), out / "model.pt")
    train_minutes = (time.time() - t_all) / 60

    if epoch_bench:
        if is0:
            bp = WORK / "bench.json"
            b = json.load(open(bp)) if bp.exists() else {}
            b[f"{world}_gpu_full_epoch_seconds"] = round(epoch_times[0], 1)
            if "1_gpu_full_epoch_seconds" in b and "2_gpu_full_epoch_seconds" in b:
                b["speedup"] = round(b["1_gpu_full_epoch_seconds"] / b["2_gpu_full_epoch_seconds"], 3)
            json.dump(b, open(bp, "w"), indent=2)
            print(json.dumps(b, indent=2))
    else:
        acc = evaluate(model, rank, world, limit=2000 if smoke else None)
        if is0:
            print(f"TEST TOP-1 ACCURACY: {acc:.4f}", flush=True)
            bp = WORK / "bench.json"
            bench = json.load(open(bp)) if bp.exists() else {}
            metrics = {
                "accuracy": round(acc, 4), "model_version": "build-0", "trained_on_batch": "none",
                "gpus": world, "train_minutes": round(train_minutes, 1), "student_id": STUDENT_ID,
                "epochs": epochs, "global_batch_size": GLOBAL_BS,
                "avg_epoch_seconds": round(sum(epoch_times) / len(epoch_times), 1),
                "benchmark": bench,
            }
            json.dump(metrics, open(out / "metrics.json", "w"), indent=2)
            json.dump(CLASSES, open(out / "classes.json", "w"))
            print(json.dumps(metrics, indent=2))
    dist.destroy_process_group()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["smoke", "epoch", "train"], required=True)
    ap.add_argument("--gpus", type=int, default=2)
    a = ap.parse_args()
    mp.spawn(worker, args=(a.gpus, a.mode), nprocs=a.gpus)
