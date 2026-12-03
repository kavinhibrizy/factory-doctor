"""Multi-branch 1D CNN, same 5-fold split as v2 (seed 2026). Validation fold is never used for
early stopping or model selection (fixed epochs). Saves OOF/test probabilities to cache/.
Usage: python cnn.py --tag cnn_a --folds 0 --seeds 0
"""
import argparse, time
import numpy as np, pandas as pd, torch
from torch import nn
import torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
from fd_lib import DATA

p = argparse.ArgumentParser()
p.add_argument('--tag', default='cnn_a'); p.add_argument('--folds', default='0,1,2,3,4')
p.add_argument('--seeds', default='0'); p.add_argument('--epochs', type=int, default=40)
p.add_argument('--bs', type=int, default=256); p.add_argument('--lr', type=float, default=2e-3)
p.add_argument('--ls', type=float, default=0.05); p.add_argument('--width', type=int, default=48)
args = p.parse_args()
DEV = 'cuda'
torch.backends.cudnn.benchmark = True

train = pd.read_csv(f'{DATA}/train_machines.csv')
CLASSES = np.array(sorted(train.label.unique())); y = np.searchsorted(CLASSES, train.label)
NORM = dict(ords=(-6.84, 1.0), hz=(-7.15, 0.96), envo=(0.76, 0.39), raw=(0, 1))


def load(split):
    d = np.load(f'cache/cnn_{split}.npz')
    out = {k: torch.from_numpy(((d[k].astype(np.float32) - NORM[k][0]) / NORM[k][1])) for k in NORM}
    out['meta'] = torch.from_numpy(d['meta'])
    return out


D_tr, D_te = load('train'), load('test')


def block(ci, co, k=7, pool=2):
    return nn.Sequential(nn.Conv1d(ci, co, k, padding=k // 2), nn.BatchNorm1d(co), nn.SiLU(),
                         nn.Conv1d(co, co, k, padding=k // 2), nn.BatchNorm1d(co), nn.SiLU(), nn.MaxPool1d(pool))


class Branch(nn.Module):
    """Positional branch: conv stack then flatten (positions = orders / Hz carry meaning)."""
    def __init__(self, L, w, n_pool, out=128, k=7):
        super().__init__()
        chans = [1] + [w * min(2 ** i, 4) for i in range(n_pool)]
        self.conv = nn.Sequential(*[block(chans[i], chans[i + 1], k) for i in range(n_pool)])
        self.fc = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(chans[-1] * (L // 2 ** n_pool), out), nn.SiLU())

    def forward(self, x):
        return self.fc(self.conv(x[:, None]))


class RawBranch(nn.Module):
    """Time-invariant branch for the waveform: conv stack then global avg+max pooling."""
    def __init__(self, w, out=128):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(1, w, 15, padding=7, stride=2), nn.BatchNorm1d(w), nn.SiLU(),
                                  block(w, w, 9), block(w, 2 * w, 7), block(2 * w, 4 * w, 5), block(4 * w, 4 * w, 3))
        self.fc = nn.Sequential(nn.Linear(8 * w, out), nn.SiLU())

    def forward(self, x):
        h = self.conv(x[:, None])
        return self.fc(torch.cat([h.mean(2), h.amax(2)], 1))


class Net(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.ords = Branch(384, w, 3)
        self.envo = Branch(256, w, 3)
        self.hz = Branch(1024, w // 2, 4)
        self.raw = RawBranch(w // 2)
        self.meta = nn.Sequential(nn.Linear(15, 64), nn.SiLU())
        self.head = nn.Sequential(nn.Linear(128 * 4 + 64, 256), nn.BatchNorm1d(256), nn.SiLU(), nn.Dropout(0.3), nn.Linear(256, 5))

    def forward(self, b):
        return self.head(torch.cat([self.ords(b['ords']), self.envo(b['envo']), self.hz(b['hz']),
                                    self.raw(b['raw']), self.meta(b['meta'])], 1))


def batch(D, idx, aug, g):
    b = {k: D[k][idx].to(DEV, non_blocking=True) for k in D}
    if aug:
        n = len(idx)
        gain = torch.randn(n, 1, device=DEV, generator=g) * 0.05          # small overall level jitter (log domain)
        b['ords'] = b['ords'] + gain / NORM['ords'][1]
        b['hz'] = b['hz'] + gain / NORM['hz'][1]
        shift = int(torch.randint(0, 2048, (1,), generator=g, device=DEV))
        b['raw'] = torch.roll(b['raw'], shift, 1)
    return b


def predict(model, D, idx):
    model.eval(); out = []
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        for s in range(0, len(idx), 1024):
            out.append(F.softmax(model(batch(D, idx[s:s + 1024], False, None)).float(), 1).cpu().numpy())
    return np.concatenate(out)


def train_one(tr_idx, seed):
    torch.manual_seed(seed); g = torch.Generator(device=DEV); g.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Net(args.width).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.02)
    steps = len(tr_idx) // args.bs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps * args.epochs, pct_start=0.15)
    yt = torch.from_numpy(y).to(DEV)
    for ep in range(args.epochs):
        model.train(); perm = rng.permutation(tr_idx)
        for s in range(steps):
            idx = perm[s * args.bs:(s + 1) * args.bs]
            b = batch(D_tr, idx, True, g)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss = F.cross_entropy(model(b).float(), yt[idx], label_smoothing=args.ls)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
    return model


folds = [int(f) for f in args.folds.split(',')]; seeds = [int(s) for s in args.seeds.split(',')]
oof = np.zeros((len(train), 5)); tp = np.zeros((len(D_te['meta']), 5)); done = np.zeros(len(train), bool)
te_idx = np.arange(len(D_te['meta'])); t0 = time.time()
for fold, (tr, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=2026).split(np.zeros(len(y)), y)):
    if fold not in folds:
        continue
    for sd in seeds:
        model = train_one(tr, 1000 * fold + sd)
        oof[va] += predict(model, D_tr, va) / len(seeds)
        tp += predict(model, D_te, te_idx) / len(seeds) / len(folds)
    done[va] = True
    print(f'fold {fold}: F1={f1_score(y[va], oof[va].argmax(1), average="macro"):.4f}  {time.time()-t0:.0f}s', flush=True)
print(f'[{args.tag}] OOF F1 on done folds = {f1_score(y[done], oof[done].argmax(1), average="macro"):.5f}')
np.save(f'cache/oof_{args.tag}.npy', oof); np.save(f'cache/test_{args.tag}.npy', tp); np.save(f'cache/done_{args.tag}.npy', done)
