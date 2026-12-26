import torch, cv2, json, random, math, time
import numpy as np
from torch import nn
from torch.nn import functional as F

torch.set_num_threads(4)
cv2.setNumThreads(1)
names = ["with_mask", "without_mask"]


def block(a, b, s=1):
    return nn.Sequential(
        nn.Conv2d(a, b, 3, s, 1, bias=False), nn.BatchNorm2d(b), nn.SiLU()
    )


class Detector(nn.Module):
    def __init__(self):
        super().__init__()
        self.base = nn.Sequential(
            block(3, 12, 2), block(12, 24, 2), block(24, 32, 2), block(32, 32)
        )
        self.down = nn.ModuleList(
            [nn.Sequential(block(32, 32, 2), block(32, 32)) for _ in range(2)]
        )
        self.head = nn.Sequential(block(32, 48), block(48, 32), nn.Conv2d(32, 6, 1))
        self.head[-1].bias.data[0] = -3

    def forward(self, x):
        x = self.base(x)
        features = [x]
        for layer in self.down:
            features.append(layer(features[-1]))
        return torch.cat([self.head(y).flatten(2) for y in features], 2).transpose(1, 2)


def read(key):
    return cv2.imread("cache/" + key + ".jpg")


def tensor(images):
    return (torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).float() - 127.5) / 64


def batch(im, labels, aug=True, S=256):
    h, w = im.shape[:2]
    scale = S / max(h, w) * (random.uniform(0.68, 1.45) if aug else 1)
    dx, dy = [(S - v * scale) * (random.random() if aug else 0.5) for v in (w, h)]
    pic = cv2.warpAffine(
        im, np.float32([[scale, 0, dx], [0, scale, dy]]), (S, S), borderValue=(114,) * 3
    )
    flip = aug and random.random() < 0.5
    if flip:
        pic = cv2.flip(pic, 1)
    if aug:
        pic = cv2.convertScaleAbs(
            pic, alpha=random.uniform(0.8, 1.2), beta=random.uniform(-18, 18)
        )
    target = np.zeros((sum((S // s) ** 2 for s in [8, 16, 32]), 6), np.float32)
    for x, y, r, b, c in labels:
        x, r = np.clip([x * scale + dx, r * scale + dx], 0, S)
        y, b = np.clip([y * scale + dy, b * scale + dy], 0, S)
        if flip:
            x, r = S - r, S - x
        if min(r - x, b - y) < 4:
            continue
        size = math.sqrt((r - x) * (b - y))
        off = 0
        for stride in (8, 16, 32):
            n = S // stride
            if (stride == 8 or size >= stride * 1.45) and (
                stride == 32 or size < stride * 3.6
            ):
                u, v = (x + r) / (2 * stride), (y + b) / (2 * stride)
                for i in range(max(0, int(u - 0.85)), min(n, int(u + 0.85) + 1)):
                    for j in range(max(0, int(v - 0.85)), min(n, int(v + 0.85) + 1)):
                        if abs(i + 0.5 - u) < 0.85 and abs(j + 0.5 - v) < 0.85:
                            target[off + j * n + i] = [
                                1,
                                c,
                                u - i - 0.5,
                                v - j - 0.5,
                                math.log((r - x) / (stride * 2.5)),
                                math.log((b - y) / (stride * 3)),
                            ]
            off += n * n
    return pic, target


def loss(out, t):
    obj = t[:, :, 0]
    pos = obj.bool()
    p = out[:, :, 0]
    focal = (
        F.binary_cross_entropy_with_logits(p, obj, reduction="none")
        * (p.sigmoid() - obj).square()
    )
    a, b = out[pos], t[pos]
    return (
        focal.sum() / max(len(a), 1)
        + F.binary_cross_entropy_with_logits(a[:, 1], b[:, 1]) * 0.6
        + 3 * F.smooth_l1_loss(a[:, 2:], b[:, 2:], beta=0.25)
    )


def train():
    random.seed(42)
    torch.manual_seed(42)
    data = json.load(open("data/split.json"))
    net = Detector().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    tr, va = [[(read(k), l) for k, l in data[s]] for s in ("train", "val")]
    val = [batch(i, l, False) for i, l in va]
    best = 1e6
    for epoch in range(1, 41):
        start = time.time()
        opt.param_groups[0]["lr"] = (
            0.0002 + 0.0028 * (1 + math.cos(math.pi * (epoch - 1) / 40)) / 2
        )
        random.shuffle(tr)
        scores = []
        for training, rows in [(True, tr), (False, val)]:
            net.train(training)
            values = []
            for i in range(0, len(rows), 32):
                items = rows[i : i + 32]
                imgs, t = zip(*([batch(*r) for r in items] if training else items))
                with torch.set_grad_enabled(training):
                    err = loss(net(tensor(imgs)), torch.from_numpy(np.stack(t)))
                    if training:
                        opt.zero_grad()
                        err.backward()
                        opt.step()
                values.append(err.item())
            scores.append(float(np.mean(values)))
        if scores[1] < best:
            best = scores[1]
            torch.save(net.state_dict(), "weights/best.pt")
        print(epoch, *scores, round(time.time() - start, 2), flush=True)


if __name__ == "__main__":
    train()
