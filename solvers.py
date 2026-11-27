import torch
from common import IMG, N, haar_fwd, haar_inv, op_norm_sq

# don't shrink the 4x4 coarse band (3 haar levels on 32x32), it holds the mean
SHRINK = torch.ones(IMG, IMG)
SHRINK[:4, :4] = 0
SHRINK = SHRINK.flatten()


def fista_wavelet(y, A, lam, iters=300, L=None):
    # min 0.5||Ax-y||^2 + lam||W x||_1, beck & teboulle 2009
    B = y.shape[0]
    L = L or op_norm_sq(A)
    W = lambda x: haar_fwd(x.view(B, IMG, IMG)).flatten(1)
    Wt = lambda c: haar_inv(c.view(B, IMG, IMG)).flatten(1)
    thr = SHRINK * lam / L
    c = W(y @ A)
    z, t = c.clone(), 1.0
    for _ in range(iters):
        u = z - W((Wt(z) @ A.T - y) @ A) / L
        c_new = torch.sign(u) * (u.abs() - thr).clamp_min(0)
        t_new = (1 + (1 + 4 * t * t) ** 0.5) / 2
        z = c_new + (t - 1) / t_new * (c_new - c)
        c, t = c_new, t_new
    return Wt(c).clamp(-1, 1).view(B, 1, IMG, IMG)


def _denoise(model, u, t):
    # E[x | x_t = u] = u + (1-t) v(u,t)
    return u + (1 - t) * model(u, torch.full((u.shape[0],), float(t)))


@torch.no_grad()
def _pnp(y, model, steps, seed, data_step):
    # martin et al. 2025: data step, renoise to level t, denoise
    g = torch.Generator().manual_seed(seed)
    B = y.shape[0]
    x = torch.zeros(B, N)
    for t in torch.linspace(0, 1, steps + 1)[:-1]:
        z = data_step(x)
        u = t * z + (1 - t) * torch.randn(B, N, generator=g)
        x = _denoise(model, u.view(B, 1, IMG, IMG), t).flatten(1)
    return x.clamp(-1, 1).view(B, 1, IMG, IMG)


def pnp_flow(y, A, model, steps=20, gamma=1.0, seed=0, L=None):
    L = L or op_norm_sq(A)
    return _pnp(y, model, steps, seed, lambda x: x - (gamma / L) * ((x @ A.T - y) @ A))


def pnp_flow_precond(y, A, model, steps=20, gamma=1.0, seed=0, ridge=1e-3):
    # step = gamma A^T (AA^T + d I)^-1 (Ax - y). gamma=1, d=0 is exact projection
    G = A @ A.T
    Ginv = torch.linalg.inv(G + ridge * G.diagonal().mean() * torch.eye(len(G)))
    return _pnp(y, model, steps, seed, lambda x: x - gamma * ((x @ A.T - y) @ Ginv) @ A)
