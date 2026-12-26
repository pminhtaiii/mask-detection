import zipfile, xml.etree.ElementTree as ET, random, json, hashlib, sys
from pathlib import Path
from collections import Counter
from PIL import Image

names = ["with_mask", "without_mask"]


def prepare(path):
    z = zipfile.ZipFile(path)
    rows = []
    seen = set()
    skipped = Counter()
    Path("cache").mkdir(exist_ok=True)
    for p in sorted(z.namelist()):
        if not p.endswith(".xml"):
            continue
        root = ET.fromstring(z.read(p))
        key = Path(p).stem
        boxes = []
        for obj in root.findall("object"):
            name = obj.findtext("name")
            boxes.append(
                [
                    int(obj.findtext("bndbox/" + q))
                    for q in ("xmin", "ymin", "xmax", "ymax")
                ]
                + [name]
            )
        if any(b[4] not in names for b in boxes):
            skipped.update(b[4] for b in boxes)
            continue
        with z.open("images/" + key + ".png") as f:
            im = Image.open(f).convert("RGB")
        digest = hashlib.sha256(im.tobytes()).hexdigest()
        if digest in seen:
            print("Duplicate", key)
            continue
        seen.add(digest)
        w, h = im.size
        s = 384 / max(w, h)
        im = im.resize((round(w * s), round(h * s)))
        im.save("cache/" + key + ".jpg", quality=95)
        labels = [
            [max(0, x) * s, max(0, y) * s, min(w, r) * s, min(h, t) * s, names.index(n)]
            for x, y, r, t, n in boxes
            if min(w, r) > max(0, x) and min(h, t) > max(0, y)
        ]
        rows.append([key, labels])
    random.Random(42).shuffle(rows)
    k = round(len(rows) * 0.15)
    splits = dict(train=rows[2 * k :], val=rows[k : 2 * k], test=rows[:k])
    print("excluded boxes", skipped)
    for a, r in splits.items():
        print(a, len(r), Counter(b[4] for _, l in r for b in l))
    Path("split.json").write_text(json.dumps(splits))


if __name__ == "__main__":
    prepare(sys.argv[1])
