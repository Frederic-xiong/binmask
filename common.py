import math
import torch
import torch.nn.functional as F
from torchvision import datasets

IMG = 32
N = IMG * IMG
FAMILIES = ["gaussian", "binary", "binary_pm"]


def load_data(name="mnist", root="./data", split="train"):
    # 28x28 -> 32x32 so the haar levels divide evenly, scaled to [-1,1]
    ds = datasets.MNIST(root, train=(split == "train"), download=True)
    x = ds.data.float().unsqueeze(1) / 255.0
    x = F.interpolate(x, size=(IMG, IMG), mode="bilinear", align_corners=False)
    return x.clamp(0, 1) * 2 - 1


def make_operator(family, ratio, seed=0):
    g = torch.Generator().manual_seed(seed)
    m = max(1, int(round(ratio * N)))
    if family == "gaussian":
        A = torch.randn(m, N, generator=g)
    elif family == "binary":
        A = (torch.rand(m, N, generator=g) < 0.5).float()
    elif family == "binary_pm":
        # (2b-1).x = 2b.x - 1.x  -> +-1 rows plus one all-ones row
        A = (torch.rand(m - 1, N, generator=g) < 0.5).float() * 2 - 1
        A = torch.cat([torch.ones(1, N), A])
    else:
        raise ValueError(family)
    return A / A.norm(dim=1, keepdim=True).clamp_min(1e-8)


def condition_number(A):
    s = torch.linalg.svdvals(A)
    return float(s[0] / s[-1])


def measure(A, x, sigma, seed=0):
    g = torch.Generator().manual_seed(seed + 12345)
    y = x.flatten(1) @ A.T
    return y + sigma * torch.randn(y.shape, generator=g)


def op_norm_sq(A):
    # s_max^2. exact svd is fine at this size (power iteration was not
    # deterministic when the top two singular values are close)
    return float(torch.linalg.matrix_norm(A, 2) ** 2)


# 2D orthonormal haar, coefficients stored in place (coarse band top-left)
def haar_fwd(x, levels=3):
    c = x.clone()
    h = x.shape[-1]
    s = 1 / math.sqrt(2)
    for _ in range(levels):
        blk = c[:, :h, :h]
        blk = torch.cat([(blk[:, :, 0::2] + blk[:, :, 1::2]) * s, (blk[:, :, 0::2] - blk[:, :, 1::2]) * s], dim=2)
        c[:, :h, :h] = torch.cat([(blk[:, 0::2] + blk[:, 1::2]) * s, (blk[:, 0::2] - blk[:, 1::2]) * s], dim=1)
        h //= 2
    return c


def haar_inv(c, levels=3):
    x = c.clone()
    h = c.shape[-1] >> (levels - 1)
    s = 1 / math.sqrt(2)
    for _ in range(levels):
        blk = x[:, :h, :h].clone()
        a, d = blk[:, : h // 2], blk[:, h // 2 :]
        rows = torch.empty_like(blk)
        rows[:, 0::2], rows[:, 1::2] = (a + d) * s, (a - d) * s
        a, d = rows[:, :, : h // 2], rows[:, :, h // 2 :]
        x[:, :h, 0:h:2], x[:, :h, 1:h:2] = (a + d) * s, (a - d) * s
        h *= 2
    return x


def to01(x):
    return ((x + 1) / 2).clamp(0, 1)


def psnr(xhat, x):
    mse = ((to01(xhat) - to01(x)) ** 2).flatten(1).mean(1)
    return (10 * torch.log10(1.0 / mse.clamp_min(1e-10))).tolist()


def ssim(xhat, x):
    from skimage.metrics import structural_similarity
    a, b = to01(xhat).squeeze(1).numpy(), to01(x).squeeze(1).numpy()
    return [float(structural_similarity(p, q, data_range=1.0)) for p, q in zip(a, b)]
