import torch

def pca(h, rank):
    h = h.float()
    h = h - h.mean(0, keepdim=True)
    r = min(rank, h.shape[0]-1, h.shape[1])
    if r < 1: raise ValueError('Not enough spatial tokens')
    _, s, v = torch.pca_lowrank(h, q=min(r+8, *h.shape), center=False, niter=3)
    v = v[:, :r]
    return v, h @ v, s[:r].square() / h.square().sum().clamp_min(1e-12)

def angles(a,b):
    if a.shape != b.shape: raise ValueError('Bases must have equal shape')
    return torch.linalg.svdvals(a.double().T @ b.double()).clamp(0,1).acos()

def distance(a,b):
    return angles(a,b).norm().item()
