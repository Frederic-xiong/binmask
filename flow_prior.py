# rectified flow on mnist. x_t = (1-t) z + t x, target velocity x - z
# (t=0 noise, t=1 data). small unet so it trains on cpu.
#   python flow_prior.py --epochs 20
import argparse
import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from common import load_data


class TimeEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 2), nn.SiLU(), nn.Linear(dim * 2, dim))

    def forward(self, t):
        half = self.dim // 2
        f = torch.exp(-math.log(10000) * torch.arange(half) / half)
        a = t[:, None] * 1000 * f[None]
        return self.mlp(torch.cat([a.sin(), a.cos()], dim=1))


class Block(nn.Module):
    def __init__(self, cin, cout, tdim):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.n1 = nn.GroupNorm(8, cout)
        self.n2 = nn.GroupNorm(8, cout)
        self.t = nn.Linear(tdim, cout)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, te):
        h = F.silu(self.n1(self.c1(x))) + self.t(te)[:, :, None, None]
        return F.silu(self.n2(self.c2(h))) + self.skip(x)


class UNet(nn.Module):
    def __init__(self, ch=32, tdim=64):
        super().__init__()
        self.te = TimeEmb(tdim)
        self.inc = nn.Conv2d(1, ch, 3, padding=1)
        self.d1 = Block(ch, ch, tdim)
        self.d2 = Block(ch, ch * 2, tdim)
        self.mid = Block(ch * 2, ch * 2, tdim)
        self.u2 = Block(ch * 4, ch, tdim)
        self.u1 = Block(ch * 2, ch, tdim)
        self.out = nn.Conv2d(ch, 1, 3, padding=1)

    def forward(self, x, t):
        te = self.te(t)
        h0 = self.d1(self.inc(x), te)            # 32
        h1 = self.d2(F.avg_pool2d(h0, 2), te)    # 16
        h = self.mid(F.avg_pool2d(h1, 2), te)    # 8
        h = self.u2(torch.cat([F.interpolate(h, scale_factor=2), h1], 1), te)
        h = self.u1(torch.cat([F.interpolate(h, scale_factor=2), h0], 1), te)
        return self.out(h)


def train(a):
    torch.manual_seed(0)
    x = load_data("mnist", split="train")
    model, ema = UNet(ch=a.ch), UNet(ch=a.ch)
    ema.load_state_dict(model.state_dict())
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4)
    print(len(x), "images", sum(p.numel() for p in model.parameters()), "params")
    step, t0 = 0, time.time()
    for ep in range(a.epochs):
        perm = torch.randperm(len(x))
        for i in range(0, len(x) - 127, 128):
            xb = x[perm[i : i + 128]]
            z = torch.randn_like(xb)
            t = torch.rand(len(xb))
            tt = t[:, None, None, None]
            loss = F.mse_loss(model((1 - tt) * z + tt * xb, t), xb - z)
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(0.999).add_(pm, alpha=0.001)
            step += 1
            if step % 200 == 0:
                print(ep, step, round(loss.item(), 4), int(time.time() - t0), flush=True)
        torch.save({"model": ema.state_dict(), "ch": a.ch}, a.out)  # save every epoch in case it gets killed


@torch.no_grad()
def sample(model, n, steps=50):
    # plain euler, only used to eyeball the prior
    x = torch.randn(n, 1, 32, 32)
    ts = torch.linspace(0, 1, steps + 1)
    for i in range(steps):
        x = x + (ts[i + 1] - ts[i]) * model(x, ts[i].expand(n))
    return x


def load_prior(path):
    ck = torch.load(path, map_location="cpu")
    m = UNet(ch=ck["ch"])
    m.load_state_dict(ck["model"])
    return m.eval()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--ch", type=int, default=32)
    p.add_argument("--out", default="prior.pt")
    train(p.parse_args())
