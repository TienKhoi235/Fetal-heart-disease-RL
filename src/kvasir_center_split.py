"""Kvasir Capsule, toàn bộ ảnh có box: chia K fold THEO VIDEO (phiên bản v1).

Khác các pilot 15/10 (243 ảnh, một split cố định): dùng mọi ảnh bệnh có box hợp lệ và xoay vòng
fold để mỗi video làm test đúng một lần. Fold được cân theo ba tiêu chí chỉ lấy từ nhãn:
số ảnh, số ảnh có box lớn (>= 10% diện tích ảnh) và số ảnh từng lớp. Không dùng dự đoán của mô hình.

Với fold ngoài k: test = fold k, validation = fold (k+1) mod K, train = ba fold còn lại.

Chạy:  python kvasir_center_split.py build     -> experiments/kvasir_center_split_v1/manifest.json
       python kvasir_center_split.py normals   -> normals.json + datasets/kvasir_capsule/normal_subset/
       python kvasir_center_split.py tests
"""
import argparse
import csv
import json
import os

import numpy as np

from package_paths import EXPERIMENTS, KVASIR, PACKAGE, load_manifest

RUN = EXPERIMENTS / 'kvasir_center_split_v1'
W = 336            # cạnh ảnh Kvasir Capsule (pixel)
K = 5              # số fold
LARGE = 0.10       # box "lớn" nếu diện tích >= 10% ảnh
MIN_SIDE = 4       # bỏ box có cạnh < 4 px sau khi cắt về biên ảnh (cùng quy ước mã cũ)
CLASSES = ['Angiectasia', 'Blood - fresh', 'Blood - hematin', 'Erosion', 'Erythema',
           'Foreign Body', 'Lymphangiectasia', 'Polyp', 'Ulcer']
# Lớp không tổn thương trong metadata -> tên gói nén trong original_archives.
NORMAL_CLASSES = {'Normal clean mucosa': 'normal_clean_mucosa', 'Ileocecal valve': 'ileocecal_valve',
                  'Pylorus': 'pylorus', 'Reduced Mucosal View': 'reduced_mucosal_view'}
NORMAL_CAP = 60
NORMAL_DIR = KVASIR.parent / 'normal_subset'


def collect():
    """Đọc metadata.csv, gom box theo ảnh. Trả về (items, thống kê bỏ qua)."""
    paths = {p.name: p for p in sorted((KVASIR / 'labelled_images').rglob('*.jpg'))}
    items, skipped = {}, {'other_class': 0, 'missing_file': 0, 'tiny_box': 0}
    with open(KVASIR / 'metadata.csv', newline='', encoding='utf-8') as f:
        for r in csv.DictReader(f, delimiter=';'):
            if not (r.get('x1') or '').strip():
                continue
            if r['finding_class'] not in CLASSES:
                skipped['other_class'] += 1
                continue
            if r['filename'] not in paths:
                skipped['missing_file'] += 1
                continue
            xs = [int(r[k]) for k in ('x1', 'x2', 'x3', 'x4')]
            ys = [int(r[k]) for k in ('y1', 'y2', 'y3', 'y4')]
            box = [max(0, min(xs)), max(0, min(ys)), min(W, max(xs)), min(W, max(ys))]
            if box[2] - box[0] < MIN_SIDE or box[3] - box[1] < MIN_SIDE:
                skipped['tiny_box'] += 1
                continue
            item = items.setdefault(r['filename'], {
                'name': r['filename'],
                'path': paths[r['filename']].resolve().relative_to(PACKAGE).as_posix(),
                'video': r['video_id'], 'frame': int(r['frame_number']),
                'cls': r['finding_class'], 'boxes': []})
            item['boxes'].append(box)
    ordered = sorted(items.values(), key=lambda x: (x['video'], x['frame'], x['name']))
    return ordered, skipped


def is_large(item):
    return max((b[2] - b[0]) * (b[3] - b[1]) for b in item['boxes']) >= LARGE * W * W


def video_table(items):
    """Mỗi video một dòng đặc trưng: [số ảnh, số ảnh box lớn, số ảnh từng lớp]."""
    videos = sorted({x['video'] for x in items})
    table = np.zeros((len(videos), 2 + len(CLASSES)))
    for x in items:
        v = videos.index(x['video'])
        table[v, 0] += 1
        table[v, 1] += is_large(x)
        table[v, 2 + CLASSES.index(x['cls'])] += 1
    return videos, table


def assign_folds(table, k=K, restarts=300, seed=0, min_videos=3):
    """Tìm phép gán video -> fold sao cho mỗi fold gần 1/k của từng cột. Tất định theo seed."""
    share = table / table.sum(0).clip(min=1)                       # mỗi cột cộng lại bằng 1
    weight = np.r_[1.0, 1.0, np.full(len(CLASSES), 1.0 / len(CLASSES))]
    n = len(table)

    def cost(a):
        sums = np.zeros((k, table.shape[1]))
        np.add.at(sums, a, share)
        short = np.clip(min_videos - np.bincount(a, minlength=k), 0, None).sum()
        return float((weight * (sums - 1.0 / k) ** 2).sum() + 10.0 * short)

    rng = np.random.RandomState(seed)
    best, best_cost = None, np.inf
    for _ in range(restarts):
        a = rng.randint(0, k, n)
        current = cost(a)
        improved = True
        while improved:                                            # leo đồi: chuyển 1 video hoặc hoán đổi 2 video
            improved = False
            for v in range(n):
                keep = a[v]
                for f in range(k):
                    if f == keep:
                        continue
                    a[v] = f
                    c = cost(a)
                    if c < current - 1e-12:
                        current, keep, improved = c, f, True
                a[v] = keep
            for v in range(n):
                for u in range(v + 1, n):
                    if a[v] == a[u]:
                        continue
                    a[v], a[u] = a[u], a[v]
                    c = cost(a)
                    if c < current - 1e-12:
                        current, improved = c, True
                    else:
                        a[v], a[u] = a[u], a[v]
        if current < best_cost - 1e-12:
            best, best_cost = a.copy(), current
    return best, best_cost


def summarize(items):
    rows = []
    for f in range(K):
        xs = [x for x in items if x['fold'] == f]
        rows.append({'fold': f, 'videos': len({x['video'] for x in xs}), 'images': len(xs),
                     'large_box_images': sum(is_large(x) for x in xs),
                     'classes': {c: sum(x['cls'] == c for x in xs) for c in CLASSES}})
    return rows


def build(args):
    items, skipped = collect()
    videos, table = video_table(items)
    assignment, final_cost = assign_folds(table)
    fold_of = {v: int(f) for v, f in zip(videos, assignment)}
    for x in items:
        x['fold'] = fold_of[x['video']]
    RUN.mkdir(parents=True, exist_ok=True)
    manifest = {'version': 'kvasir_center_split_v1', 'k': K, 'image_size': W, 'classes': CLASSES,
                'large_box_area_fraction': LARGE, 'seed': 0, 'skipped_rows': skipped,
                'rotation': 'outer fold k: test=k, validation=(k+1) mod K, train=the rest',
                'video_fold': fold_of, 'items': items}
    (RUN / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False), encoding='utf-8')
    summary = {'images': len(items), 'videos': len(videos), 'cost': final_cost,
               'multi_box_images': sum(len(x['boxes']) > 1 for x in items), 'folds': summarize(items)}
    (RUN / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print('images', len(items), '| videos', len(videos), '| skipped', skipped)
    for r in summary['folds']:
        print('fold', r['fold'], '| videos', r['videos'], '| images', r['images'], '| large', r['large_box_images'],
              '|', ' '.join(f'{c[:6]}={n}' for c, n in r['classes'].items() if n))


def normals(args):
    """Trích một tập con ảnh KHÔNG tổn thương (đã được gán nhãn bình thường) từ các gói nén gốc.

    Mỗi (video, lớp) lấy tối đa NORMAL_CAP ảnh, rải đều theo số frame. Ảnh mang fold của video nếu video
    thuộc split tổn thương; video không có ảnh tổn thương nào nhận fold = -1 (dùng được làm train ở mọi fold).
    """
    import tarfile
    from pathlib import PurePosixPath
    from PIL import Image
    video_fold = json.loads((RUN / 'manifest.json').read_text(encoding='utf-8'))['video_fold']
    groups = {}
    with open(KVASIR / 'metadata.csv', newline='', encoding='utf-8') as f:
        for r in csv.DictReader(f, delimiter=';'):
            if r['finding_class'] in NORMAL_CLASSES and not (r.get('x1') or '').strip():
                groups.setdefault((r['video_id'], r['finding_class']), []).append((int(r['frame_number']), r['filename']))
    wanted = {}
    for (video, cls), rows in sorted(groups.items()):
        rows.sort()
        keep = sorted(set(np.linspace(0, len(rows) - 1, min(NORMAL_CAP, len(rows))).round().astype(int).tolist()))
        for j in keep:
            wanted[rows[j][1]] = {'name': rows[j][1], 'video': video, 'frame': rows[j][0], 'cls': cls,
                                  'fold': video_fold.get(video, -1)}
    found = set()
    for cls, stem in NORMAL_CLASSES.items():
        target = NORMAL_DIR / stem
        target.mkdir(parents=True, exist_ok=True)
        with tarfile.open(KVASIR.parent / 'original_archives' / f'{stem}.tar.gz', 'r|gz') as tar:
            for member in tar:
                name = PurePosixPath(member.name).name          # chỉ lấy tên tệp, bỏ mọi thư mục trong gói
                if not member.isfile() or not name.lower().endswith('.jpg'):
                    continue
                item = wanted.get(name)
                if item is None or item['cls'] != cls:
                    continue
                (target / name).write_bytes(tar.extractfile(member).read())
                with Image.open(target / name) as im:
                    assert im.size == (W, W), (name, im.size)
                item['path'] = (target / name).resolve().relative_to(PACKAGE).as_posix()
                found.add(name)
        print(cls, '->', sum(wanted[n]['cls'] == cls for n in found), 'ảnh', flush=True)
    missing = sorted(set(wanted) - found)
    assert not missing, f'{len(missing)} ảnh có trong metadata nhưng không có trong gói nén, ví dụ {missing[:3]}'
    items = sorted(wanted.values(), key=lambda x: (x['video'], x['frame'], x['name']))
    out = {'version': 'kvasir_center_split_v1/normals', 'cap_per_video_class': NORMAL_CAP,
           'classes': list(NORMAL_CLASSES), 'fold_minus_one': 'video without any box-labelled lesion image', 'items': items}
    (RUN / 'normals.json').write_text(json.dumps(out, ensure_ascii=False), encoding='utf-8')
    folds = np.array([x['fold'] for x in items])
    print('normals', len(items), '| videos', len({x['video'] for x in items}),
          '| theo fold', {int(f): int((folds == f).sum()) for f in sorted(set(folds.tolist()))})


def within(args):
    """Cách chia TRONG TỪNG VIDEO (theo yêu cầu 26/11/2026): mỗi (video, lớp bệnh) góp ảnh cho cả train lẫn test.

    Các frame của một (video, lớp) được xếp theo thời gian rồi cắt khối: 65% đầu train | 10% validation | 5% bỏ làm đệm |
    20% cuối test. Cắt theo khối thời gian (không rút ngẫu nhiên) để frame test không nằm xen giữa các frame train.
    Nhóm dưới 8 ảnh cho hết vào train. LƯU Ý: test ở đây là CÙNG bệnh nhân, CÙNG tổn thương với train, khác thời điểm;
    nó đo khả năng với ca đã gặp, không đo khả năng với bệnh nhân mới (việc đó là của manifest.json 5 fold).
    """
    manifest = json.loads((RUN / 'manifest.json').read_text(encoding='utf-8'))
    groups = {}
    for x in manifest['items']:
        groups.setdefault((x['video'], x['cls']), []).append(x)
    for xs in groups.values():
        xs.sort(key=lambda x: x['frame'])
        n = len(xs)
        if n < 8:
            for x in xs:
                x['part'] = 'train'
            continue
        n_test, n_gap, n_val = max(1, round(0.20 * n)), max(1, round(0.05 * n)), max(1, round(0.10 * n))
        n_train = n - n_test - n_gap - n_val
        for i, x in enumerate(xs):
            x['part'] = 'train' if i < n_train else 'val' if i < n_train + n_val else 'gap' if i < n - n_test else 'test'
    manifest['version'] = 'kvasir_center_split_v1/within_video'
    manifest['rotation'] = 'single split; fold index is ignored'
    (RUN / 'manifest_within_video.json').write_text(json.dumps(manifest, ensure_ascii=False), encoding='utf-8')
    for part in ('train', 'val', 'gap', 'test'):
        xs = [x for x in manifest['items'] if x['part'] == part]
        print(f'{part:<5}', len(xs), 'ảnh |', len({x['video'] for x in xs}), 'video |',
              ' '.join(f'{c[:6]}={sum(x["cls"] == c for x in xs)}' for c in CLASSES))


def load_split():
    """Manifest với đường dẫn ảnh tuyệt đối. Đặt biến môi trường KVASIR_SPLIT=within để dùng cách chia trong từng video."""
    name = 'manifest_within_video.json' if os.environ.get('KVASIR_SPLIT') == 'within' else 'manifest.json'
    return load_manifest(RUN / name)


def load_normals():
    return load_manifest(RUN / 'normals.json')


def fold_indices(manifest, k):
    """Chỉ số ảnh (train, validation, test) cho fold ngoài k. Với manifest chia trong từng video thì k bị bỏ qua."""
    if 'part' in manifest['items'][0]:
        part = np.array([x['part'] for x in manifest['items']])
        return np.where(part == 'train')[0], np.where(part == 'val')[0], np.where(part == 'test')[0]
    fold = np.array([x['fold'] for x in manifest['items']])
    val = (k + 1) % manifest['k']
    return np.where((fold != k) & (fold != val))[0], np.where(fold == val)[0], np.where(fold == k)[0]


def tests(args):
    from pathlib import Path
    table = np.array([[10, 0] + [0] * len(CLASSES)] * 10, float)
    a, _ = assign_folds(table, restarts=5)
    assert np.bincount(a, minlength=K).tolist() == [2] * K, 'mười video bằng nhau phải chia đều 2 video/fold'
    m = load_split()
    items = m['items']
    video_fold = {}
    for x in items:
        assert video_fold.setdefault(x['video'], x['fold']) == x['fold'], 'một video nằm ở hai fold'
        assert Path(x['path']).is_file(), x['path']
        for b in x['boxes']:
            assert 0 <= b[0] < b[2] <= W and 0 <= b[1] < b[3] <= W, (x['name'], b)
    assert len({x['name'] for x in items}) == len(items)
    for k in range(K):
        tr, va, te = fold_indices(m, k)
        groups = [{items[i]['video'] for i in ids} for ids in (tr, va, te)]
        assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
        assert len(tr) + len(va) + len(te) == len(items) and min(len(tr), len(va), len(te)) > 0
    again, _ = collect()
    assert [x['name'] for x in again] == [x['name'] for x in items], 'manifest không khớp metadata hiện tại'
    print('SPLIT TESTS PASSED:', len(items), 'images,', len(video_fold), 'videos,', K, 'folds')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=['build', 'normals', 'within', 'tests'])
    args = p.parse_args()
    globals()[args.stage](args)
