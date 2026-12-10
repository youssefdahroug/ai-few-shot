import torch, torch.nn as nn, torch.nn.functional as F

class EmbeddingNet(nn.Module):
    """4-block CNN: 28x28 -> 64-d embedding. ~110k params."""
    def __init__(self, width=32, out_dim=64):
        super().__init__()
        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                                 nn.MaxPool2d(2))
        self.body = nn.Sequential(block(1, width), block(width, width * 2),
                                  block(width * 2, width * 2), block(width * 2, out_dim))
        self.out_dim = out_dim

    def forward(self, x):
        return self.body(x).flatten(1)

def prototypes(feat, y, n_way):
    d = feat.shape[1]
    p = torch.zeros(n_way, d, device=feat.device)
    p.index_add_(0, y, feat)
    cnt = torch.zeros(n_way, device=feat.device).index_add_(0, y, torch.ones_like(y, dtype=torch.float))
    return p / cnt.unsqueeze(1)

def proto_logits(feat_support, y_support, feat_query, n_way):
    p = prototypes(feat_support, y_support, n_way)
    return -torch.cdist(feat_query, p)
