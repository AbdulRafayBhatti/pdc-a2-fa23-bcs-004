import sys, time, numpy as np
from pathlib import Path
from multiprocessing import Pool
from PIL import Image
from torchvision import transforms

DATA_ROOT = Path("/kaggle/input/datasets/dansbecker/food-101/food-101/food-101")
IMG_DIR = DATA_ROOT / "images"
WORK = Path("/kaggle/working")
CACHE = Path("/tmp/cache"); CACHE.mkdir(exist_ok=True)
S = 256
tf = transforms.Compose([transforms.Resize(S), transforms.CenterCrop(S)])
CLASSES = sorted(l.strip() for l in open(DATA_ROOT / "meta" / "classes.txt") if l.strip())
C2I = {c: i for i, c in enumerate(CLASSES)}

def work(a):
    path, n, i, rel = a
    arr = np.asarray(tf(Image.open(IMG_DIR / f"{rel}.jpg").convert("RGB")), dtype=np.uint8)
    mm = np.memmap(path, dtype=np.uint8, mode="r+", shape=(n, S, S, 3))
    mm[i] = arr
    mm.flush()
    return i

def build(name):
    ids = [l.strip() for l in open(WORK / f"{name}.txt") if l.strip()]
    n = len(ids)
    path = str(CACHE / f"{name}_x.u8")
    np.memmap(path, dtype=np.uint8, mode="w+", shape=(n, S, S, 3)).flush()
    np.save(CACHE / f"{name}_y.npy", np.array([C2I[r.split("/")[0]] for r in ids], dtype=np.int64))
    t0 = time.time()
    with Pool(4) as p:
        for k, _ in enumerate(p.imap_unordered(work, [(path, n, i, r) for i, r in enumerate(ids)], chunksize=64), 1):
            if k % 5000 == 0 or k == n:
                print(f"{name}: {k}/{n}  {time.time()-t0:.0f}s", flush=True)

if __name__ == "__main__":
    build("train"); build("test")
    print("DONE")
