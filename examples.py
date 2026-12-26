from evaluate import *
import shutil

t = json.load(open("results/metrics.json"))["threshold"]
rows = json.load(open("results/test.json"))
Path("samples").mkdir(exist_ok=True)


def inspect(row):
    key, gt, p = row
    p = [r for r in p if r[5] >= t]
    hits = [
        measure([(key, gt, p)], c)[1](t)["tp"] if any(b[4] == c for b in gt) else 0
        for c in range(2)
    ]
    return key, p, hits, len(gt), len(p) - sum(hits)


results = [inspect(row) for row in rows]
first = max(
    results,
    key=lambda r: (
        min(r[2]) > 0,
        sum(r[2]) == r[3] and r[4] == 0,
        min(4, sum(r[2])),
        -r[4],
        -r[3],
    ),
)
second = max(
    [r for r in results if r[0] != first[0]],
    key=lambda r: (
        r[2][1] > 0 and r[4] == 0 and r[3] == sum(r[2]),
        r[2][1] > 0,
        -abs(2 - r[3]),
        sum(r[2]),
    ),
)
third = max(
    [r for r in results if r[0] not in [first[0], second[0]]],
    key=lambda r: (0 < sum(r[2]) < r[3] and r[4] == 0, -abs(4 - r[3]), sum(r[2])),
)
cases = []
for key, p, h, n, fp in (first, second, third):
    shutil.copy("cache/" + key + ".jpg", "samples/")
    cv2.imwrite("samples/" + key + "_pred.jpg", draw(read(key), p))
    note = f"Ảnh có {n} khuôn mặt được gán nhãn. Mô hình phát hiện đúng {sum(h)} vị trí và lớp ({h[0]} đeo đúng, {h[1]} không đeo), bỏ sót {n - sum(h)} và có {fp} dự đoán thừa."
    print(key, note)
    cases.append([key, note])
Path("results/cases.json").write_text(json.dumps(cases, ensure_ascii=False))
