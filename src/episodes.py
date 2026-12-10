"""Episode sampler for N-way K-shot Q-query tasks."""
import numpy as np, torch

def normalize(x_uint8):
    x = torch.from_numpy(x_uint8).float().div_(255.0)
    return (x - 0.5) / 0.5

def make_episode(x, y, classes, rng, n_way, k_shot, q_query, augment=0):
    """Returns support tensors, query tensors and query labels (0..n_way-1)."""
    picked = rng.choice(classes, size=n_way, replace=False)
    xs, ys, xq, yq = [], [], [], []
    for j, c in enumerate(picked):
        idx = np.flatnonzero(y == c)
        rng.shuffle(idx)
        need = k_shot + q_query
        if len(idx) < need:
            idx = rng.choice(idx, size=need, replace=False)
        sup, qry = idx[:k_shot], idx[k_shot:need]
        xs.append(x[sup]); ys.append(np.full(k_shot, j))
        xq.append(x[qry]); yq.append(np.full(q_query, j))
    S = normalize(np.concatenate(xs))[:, None]
    Q = normalize(np.concatenate(xq))[:, None]
    if augment:
        S = shift(S, rng, augment); Q = shift(Q, rng, 0)
    return S, torch.from_numpy(np.concatenate(ys)).long(), Q, torch.from_numpy(np.concatenate(yq)).long()

def shift(x, rng, max_px):
    """Random translation by up to max_px pixels (cheap augmentation)."""
    if max_px <= 0:
        return x
    dx = int(rng.integers(-max_px, max_px + 1)); dy = int(rng.integers(-max_px, max_px + 1))
    return torch.roll(x, shifts=(dy, dx), dims=(2, 3))
