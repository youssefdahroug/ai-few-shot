"""Episodic (prototypical network) training on the 800 background training characters."""
import os, sys, json, time, argparse, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import load
from model import EmbeddingNet, proto_logits
from episodes import make_episode

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--seconds", type=int, default=0)
    ap.add_argument("--episodes-per-step", type=int, default=4)
    ap.add_argument("--n-way", type=int, default=10)
    ap.add_argument("--q", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(ROOT, "weights", "protonet.pt"))
    a = ap.parse_args()

    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    x, y, classes = load("background")
    rng2 = np.random.default_rng(123)
    perm = rng2.permutation(len(classes))
    train_classes = perm[:800]; val_classes = perm[800:]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)

    net = EmbeddingNet(); opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    start = 0; hist = []
    if os.path.exists(a.out):
        ck = torch.load(a.out, map_location="cpu", weights_only=False)
        net.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        start = ck["step"]; hist = ck.get("hist", [])
        print("resumed at step", start)
    t0 = time.time()
    net.train()
    for step in range(start, a.steps):
        losses = []
        for _ in range(a.episodes_per_step):
            k = int(rng.choice([1, 5]))
            S, ys, Q, yq = make_episode(x, y, train_classes, rng, a.n_way, k, a.q, augment=2)
            logits = proto_logits(net(S), ys, net(Q), a.n_way)
            losses.append(F.cross_entropy(logits, yq))
        loss = torch.stack(losses).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 50 == 0:
            print(f"step {step} loss {loss.item():.4f} elapsed {time.time()-t0:.0f}s", flush=True)
        if step % 250 == 0 and step:
            hist.append({"step": step, "loss": float(loss.item())})
            torch.save({"model": net.state_dict(), "opt": opt.state_dict(), "step": step, "hist": hist}, a.out)
        if a.seconds and time.time() - t0 > a.seconds:
            print("time budget hit at step", step, flush=True)
            torch.save({"model": net.state_dict(), "opt": opt.state_dict(), "step": step + 1, "hist": hist}, a.out)
            print("saved", a.out)
            return
    torch.save({"model": net.state_dict(), "opt": opt.state_dict(), "step": a.steps, "hist": hist}, a.out)
    print("saved", a.out)

if __name__ == "__main__":
    main()
