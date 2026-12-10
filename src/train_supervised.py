"""Baseline: ordinary 800-way classifier on the same training characters.
Its penultimate 64-d features are reused as an embedding for prototype episodes."""
import os, sys, time, argparse, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import load
from model import EmbeddingNet
from episodes import normalize

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

class Classifier(nn.Module):
    def __init__(self, n_classes, width=32, out_dim=64):
        super().__init__()
        self.emb = EmbeddingNet(width, out_dim)
        self.head = nn.Linear(out_dim, n_classes)
    def forward(self, x):
        return self.head(self.emb(x))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seconds", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(ROOT, "weights", "supervised.pt"))
    a = ap.parse_args()
    torch.manual_seed(0); rng = np.random.default_rng(0)
    x, y, classes = load("background")
    perm = np.random.default_rng(123).permutation(len(classes))
    tr = perm[:800]
    keep = np.isin(y, tr)
    xt, yt = x[keep], y[keep]
    remap = {c: i for i, c in enumerate(tr)}
    yt = np.array([remap[v] for v in yt], dtype=np.int64)
    X = normalize(xt)[:, None]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    net = Classifier(800); opt = torch.optim.Adam(net.parameters(), a.lr)
    t0 = time.time(); n = len(X)
    for ep in range(a.epochs):
        idx = rng.permutation(n); tot = cor = 0; ls = 0.0
        for i in range(0, n, a.bs):
            b = torch.from_numpy(idx[i:i + a.bs])
            logits = net(X[b]); loss = F.cross_entropy(logits, torch.from_numpy(yt[b.numpy()]))
            opt.zero_grad(); loss.backward(); opt.step()
            ls += float(loss) * len(b); cor += int((logits.argmax(1) == torch.from_numpy(yt[b.numpy()])).sum()); tot += len(b)
        print(f"epoch {ep} loss {ls/tot:.4f} acc {cor/tot:.4f} elapsed {time.time()-t0:.0f}s", flush=True)
        torch.save({"model": net.state_dict(), "epoch": ep}, a.out)
        if a.seconds and time.time() - t0 > a.seconds:
            print("time budget hit"); return
    print("saved", a.out)

if __name__ == "__main__":
    main()
