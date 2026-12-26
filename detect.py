from model import *

torch.set_num_threads(1)


def load():
    net = Detector()
    net.load_state_dict(torch.load("best.pt", map_location="cpu", weights_only=True))
    return net.eval()


@torch.no_grad()
def predict(net, im, threshold=0.10):
    h, w = im.shape[:2]
    boxes = []
    for S in [256, 448]:
        scale = S / max(h, w)
        dx, dy = (S - w * scale) / 2, (S - h * scale) / 2
        img = batch(im, [], False, S)[0]
        out = net(tensor([img]))[0].numpy()
        for stride in (8, 16, 32):
            n = S // stride
            a, out = out[: n * n], out[n * n :]
            obj, p = 1 / (1 + np.exp(-a[:, :2].T.clip(-30, 30)))
            score = obj * np.maximum(p, 1 - p)
            i = np.flatnonzero(score >= threshold)
            if len(i) == 0:
                continue
            u, v, l, r = a[i, 2:].T
            x = ((i % n + 0.5 + u) * stride - dx) / scale
            y = ((i // n + 0.5 + v) * stride - dy) / scale
            bw, bh = np.exp(l) * stride * 2.5 / scale, np.exp(r) * stride * 3 / scale
            x1, y1 = np.maximum(0, x - bw / 2), np.maximum(0, y - bh / 2)
            x2, y2 = np.minimum(w, x + bw / 2), np.minimum(h, y + bh / 2)
            valid = (x2 > x1) & (y2 > y1)
            boxes.append(
                np.column_stack((x1, y1, x2 - x1, y2 - y1, p[i] > 0.5, score[i]))[valid]
            )
    if not boxes:
        return []
    a = np.concatenate(boxes)
    if not len(a):
        return []
    ids = cv2.dnn.NMSBoxes(a[:, :4].tolist(), a[:, 5].tolist(), 0.0, 0.35, top_k=600)
    a[:, 2:4] += a[:, :2]
    return a[list(ids)][:100].tolist()


def draw(im, pred):
    pic = im.copy()
    for x, y, r, b, c, s in pred:
        color = [(70, 190, 20), (10, 75, 245)][int(c)]
        x, y, r, b = map(int, (x, y, r, b))
        cv2.rectangle(pic, (x, y), (r, b), color, 2)
        text = ("M" if c == 0 else "N") + f" {s:.2f}"
        x = min(x, max(0, pic.shape[1] - 60))
        y = max(15, y)
        cv2.rectangle(pic, (x, y - 15), (x + 59, y), color, -1)
        cv2.putText(
            pic,
            text,
            (x + 2, y - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )
    return pic
