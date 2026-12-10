"""Run one 5-way 1-shot episode from the unseen characters and print the call."""
import os, sys, argparse, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import load
from model import EmbeddingNet, proto_logits
from episodes import make_episode
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--shots", type=int, default=1)
    ap.add_argument("--way", type=int, default=5)
    a = ap.parse_args()
    x, y, classes = load("evaluation")
    rng = np.random.default_rng(a.seed)
    S, ys, Q, yq = make_episode(x, y, np.arange(len(classes)), rng, a.way, a.shots, 15)
    net = EmbeddingNet()
    net.load_state_dict(torch.load(os.path.join(ROOT, "weights", "protonet.pt"), map_location="cpu", weights_only=False)["model"])
    net.eval()
    with torch.no_grad():
        logits = proto_logits(net(S), ys, net(Q), a.way)
    pred = logits.argmax(1)
    print(f"{a.way}-way {a.shots}-shot episode (seed {a.seed}), {len(yq)} query characters from unseen alphabets")
    print("query   true  pred  ok")
    for i, (t, p) in enumerate(zip(yq.tolist(), pred.tolist())):
        print(f"{i:5d} {t:5d} {p:5d}  {'y' if t == p else 'n'}")
    print(f"episode accuracy: {float((pred == yq).float().mean()):.3f}")

if __name__ == "__main__":
    main()
