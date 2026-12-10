"""Evaluate four methods on the same fixed episode sets drawn from the 659 unseen
evaluation characters: chance, raw-pixel prototypes, supervised-CNN features,
and the episodically trained prototypical network."""
import os, sys, json, argparse, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import load
from model import EmbeddingNet, proto_logits
from episodes import make_episode

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def build_episodes(n_ep, n_way, k_shot, q_query, seed=999):
    x, y, classes = load("evaluation")
    rng = np.random.default_rng(seed)
    eps = [make_episode(x, y, np.arange(len(classes)), rng, n_way, k_shot, q_query) for _ in range(n_ep)]
    return eps

def acc_from_feats(feat_fn, eps, n_way):
    accs = []
    for S, ys, Q, yq in eps:
        with torch.no_grad():
            logits = proto_logits(feat_fn(S), ys, feat_fn(Q), n_way)
        accs.append(float((logits.argmax(1) == yq).float().mean()))
    return accs

def pixel_feats(x):
    return x.flatten(1)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=600)
    ap.add_argument("--n-way", type=int, default=5)
    ap.add_argument("--k", type=int, default=0, help="single shot setting to run (0 = both)")
    ap.add_argument("--out", default=os.path.join(ROOT, "results_fewshot.json"))
    a = ap.parse_args()
    pn = EmbeddingNet()
    ck = torch.load(os.path.join(ROOT, "weights", "protonet.pt"), map_location="cpu", weights_only=False)
    pn.load_state_dict(ck["model"]); pn.eval()
    sup = None
    sp = os.path.join(ROOT, "weights", "supervised.pt")
    if os.path.exists(sp):
        from train_supervised import Classifier
        sup = Classifier(800)
        sup.load_state_dict(torch.load(sp, map_location="cpu", weights_only=False)["model"])
        sup.eval()
    res = {"n_way": a.n_way, "episodes": a.episodes, "protonet_step": ck.get("step")}
    if os.path.exists(a.out):
        res.update(json.load(open(a.out)))
    for k in ([a.k] if a.k else [1, 5]):
        eps = build_episodes(a.episodes, a.n_way, k, 15)
        row = {"chance": 1.0 / a.n_way}
        row["pixel"] = float(np.mean(acc_from_feats(pixel_feats, eps, a.n_way)))
        if sup is not None:
            row["supervised"] = float(np.mean(acc_from_feats(lambda t: sup.emb(t), eps, a.n_way)))
        pacc = acc_from_feats(lambda t: pn(t), eps, a.n_way)
        row["protonet"] = float(np.mean(pacc))
        row["protonet_ci95"] = float(1.96 * np.std(pacc) / np.sqrt(len(pacc)))
        res[f"{a.n_way}way_{k}shot"] = row
        print(f"{a.n_way}-way {k}-shot:", {k2: round(v, 4) for k2, v in row.items()}, flush=True)
        json.dump(res, open(a.out, "w"), indent=2)
    print("wrote", a.out)

if __name__ == "__main__":
    main()
