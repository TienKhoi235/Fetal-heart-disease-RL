"""Ghép NHANH ba bộ tìm tâm đã có (heatmap có giám sát, agent DQN, agent PCL) bằng bỏ phiếu theo đồng thuận.

Không huấn luyện gì thêm, không dùng GPU: chỉ đọc tâm dự đoán đã lưu trên tập test của từng fold.
Quy tắc (không đọc GT): tìm nhóm tâm đông nhất nằm trong bán kính R của nhau; lấy trung bình nhóm đó.
Nếu không có hai tâm nào đồng thuận thì dùng tâm của mô hình dự phòng.
R và mô hình dự phòng KHÔNG được chỉnh trên test: in mọi biến thể để thấy độ nhạy, R = 16 px là giá trị định trước
(gấp đôi dung sai 8 px).

Box hoàn chỉnh = tâm đã ghép + kích thước do baseline dự đoán (đã lưu), cắt về biên ảnh.

Chạy:  python center_fusion_quick.py
"""
import json

import numpy as np

from center_heatmap_baseline import RUN as BASELINE_RUN
from center_rl_agent import RUN as RL_RUN
from kvasir_center_split import K, W
from package_paths import EXPERIMENTS

OUT = EXPERIMENTS / 'center_fusion_quick'
LARGE = ('Blood - fresh', 'Polyp', 'Foreign Body')


def load(run_dir):
    return {x['name']: x for k in range(K) for x in json.loads((run_dir / f'fold{k}' / 'result.json').read_text(encoding='utf-8'))['records']}


def iou(a, b):
    inter = np.clip(np.minimum(a[:, 2:], b[:, 2:]) - np.maximum(a[:, :2], b[:, :2]), 0, None).prod(1)
    union = (a[:, 2:] - a[:, :2]).prod(1) + (b[:, 2:] - b[:, :2]).prod(1) - inter
    return inter / np.clip(union, 1e-6, None)


def box(centre, size):
    return np.clip(np.concatenate([centre - size / 2, centre + size / 2], 1), 0, W)


def fuse(centres, radius, fallback):
    """centres [n, M, 2] -> tâm ghép [n, 2], số phiếu [n]."""
    d = np.linalg.norm(centres[:, :, None] - centres[:, None], axis=-1)              # [n, M, M]
    near = d <= radius
    votes = near.sum(2)
    key = votes * 1e6 - d.sum(2)                                                    # nhiều phiếu nhất; hòa thì chọn tâm nằm giữa nhất
    lead = key.argmax(1)
    rows = np.arange(len(centres))
    group = near[rows, lead]
    fused = (centres * group[..., None]).sum(1) / group.sum(1, keepdims=True)
    alone = votes[rows, lead] == 1
    fused[alone] = centres[alone, fallback]
    return fused, votes[rows, lead]


def main():
    base, dqn, pcl = load(BASELINE_RUN / 'main'), load(RL_RUN / 'dqn'), load(RL_RUN / 'pcl')
    names = sorted(base)
    gt = np.array([base[n]['gt'] for n in names], float)
    gt_centre, gt_size = (gt[:, :2] + gt[:, 2:]) / 2, gt[:, 2:] - gt[:, :2]
    pred = np.array([base[n]['pred'] for n in names], float)
    members = {'baseline': (pred[:, :2] + pred[:, 2:]) / 2,
               'dqn': np.array([dqn[n]['centre'] for n in names], float), 'pcl': np.array([pcl[n]['centre'] for n in names], float)}
    base_size = pred[:, 2:] - pred[:, :2]                                           # kích thước baseline (box gần biên đã bị cắt)
    fold = np.array([base[n]['fold'] for n in names])
    large = np.array([base[n]['cls'] in LARGE for n in names])

    def score(centre):
        return {'centre_ok': iou(box(centre, gt_size), gt) >= 0.5, 'near8': np.abs(centre - gt_centre).max(1) <= 8,
                'box_ok': iou(box(centre, base_size), gt) >= 0.5}

    def line(label, s, mask=None):
        m = np.ones(len(names), bool) if mask is None else mask
        return f"{label:<34} dung voi co GT {s['centre_ok'][m].mean():6.1%}  tam<=8px {s['near8'][m].mean():6.1%}  box (co baseline) {s['box_ok'][m].mean():6.1%}"

    results = {}
    print('--- tung mo hinh rieng le')
    for name, c in members.items():
        results[name] = score(c)
        print(line(name, results[name]))
    stack = np.stack([members['baseline'], members['dqn'], members['pcl']], 1)
    order = ['baseline', 'dqn', 'pcl']
    print('--- ghep theo dong thuan (R, du phong)')
    for radius in (8, 16, 32):
        for fb in ('baseline', 'dqn'):
            fused, votes = fuse(stack, radius, order.index(fb))
            tag = f'fuse R={radius} fallback={fb}'
            results[tag] = {**score(fused), 'votes': votes}
            print(line(tag, results[tag]), ' | 3 phieu', f'{(votes == 3).mean():.1%}', '2 phieu', f'{(votes == 2).mean():.1%}', '1 phieu', f'{(votes == 1).mean():.1%}')
    main_tag = 'fuse R=16 fallback=baseline'
    s = results[main_tag]
    print('--- chi tiet quy tac dinh truoc:', main_tag)
    print(line('khu tru', s, ~large))
    print(line('lon / lan toa', s, large))
    for k in range(K):
        print(line(f'fold {k}', s, fold == k), '| baseline', f"{results['baseline']['centre_ok'][fold == k].mean():.1%}",
              'dqn', f"{results['dqn']['centre_ok'][fold == k].mean():.1%}", 'pcl', f"{results['pcl']['centre_ok'][fold == k].mean():.1%}")
    print('--- do chinh xac theo so phieu (R=16)')
    for v in (3, 2, 1):
        m = s['votes'] == v
        print(f'{v} phieu: {m.mean():6.1%} so anh | dung voi co GT {s["centre_ok"][m].mean():6.1%} | box {s["box_ok"][m].mean():6.1%}')
    m = s['votes'] >= 2
    print(f'>=2 phieu: {m.mean():6.1%} so anh | dung voi co GT {s["centre_ok"][m].mean():6.1%} | box {s["box_ok"][m].mean():6.1%}')

    OUT.mkdir(parents=True, exist_ok=True)
    summary = {tag: {k: float(v.mean()) for k, v in r.items() if k != 'votes'} for tag, r in results.items()}
    summary['_rule'] = 'largest group of centres within R px of the leader; mean of the group; fallback when nobody agrees. R=16, fallback=baseline fixed in advance.'
    (OUT / 'results.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
