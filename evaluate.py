from detect import *
from pathlib import Path


def iou(a, b):
    inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1])
    )
    return inter / (
        (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    )


def measure(rows, c, overlap=0.5):
    flags = []
    total = 0
    for key, labels, pred in rows:
        gt = [b for b in labels if b[4] == c]
        total += len(gt)
        for p in pred:
            if p[4] != c:
                continue
            v, j = max(((iou(p, b), j) for j, b in enumerate(gt)), default=(0, None))
            if v >= overlap:
                gt.pop(j)
            flags.append((p[5], int(v >= overlap)))
    flags.sort(key=lambda a: -a[0])
    scores = np.array([f[0] for f in flags])
    tp = np.cumsum([f[1] for f in flags])
    prec = tp / np.arange(1, len(tp) + 1)
    ap = (
        sum(max(prec[tp >= r * total], default=0) for r in np.linspace(0, 1, 101)) / 101
    )

    def stats(t):
        n = int((scores >= t).sum())
        k = int(tp[n - 1]) if n else 0
        return dict(
            tp=k,
            fp=n - k,
            fn=total - k,
            P=k / max(1, n),
            R=k / total,
            F1=2 * k / (n + total),
        )

    return ap, stats


def evaluate():
    net = load()
    for part in ["val", "test"]:
        rows = [
            [k, l, predict(net, read(k), 0.03)]
            for k, l in json.load(open("data/split.json"))[part]
        ]
        Path("results/" + part + ".json").write_text(json.dumps(rows))
        funcs = [measure(rows, c)[1] for c in range(2)]
        if part == "val":
            threshold = max(
                [i / 100 for i in range(5, 81)],
                key=lambda t: sum(f(t)["F1"] for f in funcs),
            )
            print("threshold", threshold, flush=True)
        else:
            results = {"threshold": threshold}
            for c in range(2):
                aps = [measure(rows, c, i / 100)[0] for i in range(50, 96, 5)]
                results[names[c]] = dict(
                    **funcs[c](threshold), AP50=aps[0], AP5095=np.mean(aps)
                )
            print(results)
            Path("results/metrics.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    evaluate()
