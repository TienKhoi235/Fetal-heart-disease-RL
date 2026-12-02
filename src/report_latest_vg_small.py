"""Render saved results only; no training or model selection on test."""
from pathlib import Path
from collections import defaultdict, Counter
import base64
import csv
import html
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image
from package_paths import EXPERIMENTS, REPORTS, load_manifest

ROOT = Path(__file__).resolve().parent
RUN = EXPERIMENTS / 'latest_vg_small_run'
OUT = REPORTS / '2026-10-15_kvasir-box-refinement'
OUT.mkdir(parents=True, exist_ok=True)
def read(name):
    return json.loads((RUN / name).read_text(encoding='utf-8'))
manifest = load_manifest(RUN/'manifest.json'); items = manifest['items']; results = read('results.json')
tags = ['temporal0', 'temporal3']
labels = {'temporal0': 'RL không thời gian', 'temporal3': 'RL ±3 frame'}
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10})

def iou(a, b):
    a = np.asarray(a); b = np.asarray(b)
    inter = np.maximum(0, np.minimum(a[..., 2:], b[..., 2:]) - np.maximum(a[..., :2], b[..., :2])).prod(-1)
    return inter / np.maximum(1e-6, (a[..., 2:] - a[..., :2]).prod(-1) + (b[..., 2:] - b[..., :2]).prod(-1) - inter)

def representatives(indices):
    groups = defaultdict(list)
    for j, idx in enumerate(indices):
        groups[items[idx]['video']].append(j)
    return [g[len(g)//2] for _, g in sorted(groups.items())]

def panel(ax, idx, box, title):
    item = items[idx]
    with Image.open(item['path']) as im:
        ax.imshow(im.convert('RGB').resize((336, 336)))
    for b, color, style in [(item['box'], '#26ff79', '-'), (box, '#ff4141', '--')]:
        x, y, x2, y2 = b
        ax.add_patch(Rectangle((x, y), x2-x, y2-y, fill=False, edgecolor=color, linewidth=1.7, linestyle=style))
    ax.set_title(f"{title}\nIoU {iou(box, item['box']):.3f}", fontsize=9)
    ax.set_xlim(0, 336); ax.set_ylim(336, 0); ax.set_xticks([]); ax.set_yticks([])

figure_info = []
for tag in tags:
    checkpoints = [0, 250, 500, 750, 1000]
    snaps = [read(f'{tag}/val_{it:04d}.json') for it in checkpoints]
    indices = snaps[0]['indices']; selected = representatives(indices)
    fig, axes = plt.subplots(len(selected), len(checkpoints), figsize=(13, 10), squeeze=False)
    for row, j in enumerate(selected):
        for col, (it, snap) in enumerate(zip(checkpoints, snaps)):
            panel(axes[row, col], indices[j], snap['trajectory'][-1][j], f'Vòng {it}')
        axes[row, 0].set_ylabel(items[indices[j]]['filename'], fontsize=7)
    fig.suptitle(f"{labels[tag]} — box trên 4 frame validation cố định\nXanh: GT · Đỏ nét đứt: agent, δ=0 (chưa áp ngưỡng chọn cuối)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, .94))
    name = f'progress_{tag}.png'; fig.savefig(OUT/name, dpi=135); plt.close(fig)
    figure_info.append((name, f'Box sau các mốc train — {labels[tag]}'))

indices = results['temporal0']['indices']; selected = representatives(indices)
fig, axes = plt.subplots(len(selected), 3, figsize=(10, 14), squeeze=False)
for row, j in enumerate(selected):
    boxes = [results['temporal0']['initial_boxes'][j]] + [results[t]['final_boxes'][j] for t in tags]
    for col, (lab, box) in enumerate(zip(['Detector ban đầu'] + [labels[t] for t in tags], boxes)):
        panel(axes[row, col], indices[j], box, lab)
    axes[row, 0].set_ylabel(items[indices[j]]['filename'], fontsize=7)
fig.suptitle('5 video test — mỗi video lấy frame giữa đoạn đã chọn\nXanh: GT · Đỏ nét đứt: box dự đoán; không chọn ảnh theo IoU', fontsize=12)
fig.tight_layout(rect=(0, 0, 1, .95)); fig.savefig(OUT/'test_boxes.png', dpi=135); plt.close(fig)
figure_info.append(('test_boxes.png', 'So sánh detector và hai cấu hình RL trên test'))

fig, axes = plt.subplots(2, 5, figsize=(14, 8), squeeze=False)
trajectory_selection = []
for row, tag in enumerate(tags):
    r = results[tag]; tr = np.asarray(r['raw_trajectory']); acts = np.asarray(r['actions'])
    # Largest observed movement, explicitly a diagnostic example, not an accuracy-selected sample.
    j = int(np.abs(tr[1:]-tr[:-1]).sum(axis=(0, 2)).argmax())
    for col, step in enumerate([0, 1, 2, 5, 10]):
        a = 22 if step == 0 or step > len(acts) else int(acts[step-1, j])
        act = 'Bắt đầu' if step == 0 else ('STOP' if a == 22 else f'Nhảy #{a-11}' if a >= 12 else f'Dịch/cạnh #{a}')
        panel(axes[row, col], r['indices'][j], tr[step, j], f'Bước {step} · {act}')
    axes[row, 0].set_ylabel(labels[tag], fontsize=10)
    trajectory_selection.append({'tag': tag, 'filename': items[r['indices'][j]]['filename'],
                                 'actions': acts[:, j].tolist(), 'boxes': tr[:, j].tolist()})
fig.suptitle('Hành trình agent — ví dụ có tổng thay đổi tọa độ lớn nhất mỗi cấu hình\nĐây là ảnh chẩn đoán chuyển động, không phải mẫu đại diện hiệu quả', fontsize=12)
fig.subplots_adjust(top=.79, bottom=.04, left=.06, right=.99, wspace=.22, hspace=.4)
fig.savefig(OUT/'coordinate_trajectory.png', dpi=135); plt.close(fig)
figure_info.append(('coordinate_trajectory.png', 'Box thay đổi theo từng bước hành động'))

fig, ax = plt.subplots(figsize=(8, 3.5))
for tag in tags:
    curve = read(f'{tag}/training.json')['curve']
    ax.plot([x['iteration'] for x in curve], [x['best_val']['net'] for x in curve], marker='o', label=labels[tag])
ax.axhline(0, color='gray', linestyle='--'); ax.set_xlabel('Vòng train'); ax.set_ylabel('Số sửa đúng − số làm hỏng')
ax.set_title('Validation: lợi ròng tốt nhất theo ngưỡng δ tại mỗi mốc')
ax.legend(); ax.grid(alpha=.2); fig.tight_layout(); fig.savefig(OUT/'validation_curve.png', dpi=150); plt.close(fig)
figure_info.insert(0, ('validation_curve.png', 'Diễn biến kết quả validation'))

preds = []; per_video = []; action_summary = {}
for tag in tags:
    r = results[tag]; idx = r['indices']; gt = np.array([items[i]['box'] for i in idx])
    before = iou(r['initial_boxes'], gt); after = iou(r['final_boxes'], gt)
    m = r['deployed']
    assert int((after >= .5).sum()) == round(m['dr_after']*len(idx))
    assert int(((before < .5) & (after >= .5)).sum()) == m['fixed']
    assert int(((before >= .5) & (after < .5)).sum()) == m['broken']
    acts = np.array(r['actions'])
    action_summary[tag] = {'move_actions': int((acts < 12).sum()),
                           'jump_actions': int(((acts >= 12) & (acts < 22)).sum()),
                           'stop_immediately_images': int((acts[0] == 22).sum())}
    for j, i in enumerate(idx):
        preds.append({'method': tag, 'filename': items[i]['filename'], 'video': items[i]['video'],
                      'iou_before': float(before[j]), 'iou_after': float(after[j]),
                      'gt': json.dumps(items[i]['box']), 'initial_box': json.dumps(r['initial_boxes'][j]),
                      'final_box': json.dumps(r['final_boxes'][j])})
    for video in sorted(set(items[i]['video'] for i in idx)):
        mask = np.array([items[i]['video'] == video for i in idx])
        per_video.append({'method': tag, 'video': video, 'n': int(mask.sum()),
                          'before_hits': int((before[mask] >= .5).sum()), 'after_hits': int((after[mask] >= .5).sum())})
for name, rows in [('predictions.csv', preds), ('per_video.csv', per_video)]:
    with (OUT/name).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
evidence = {'manifest': manifest, 'results': results, 'sources': read('sources.json'),
            'actions': action_summary, 'trajectory_examples': trajectory_selection, 'per_video': per_video}
(OUT/'evidence.json').write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding='utf-8')

b = results['temporal0']['deployed']
table = '| Phương pháp | Đúng / 52 | Tỉ lệ IoU ≥ 0,5 | IoU trung bình | Sửa đúng / làm hỏng |\n|---|---:|---:|---:|---:|\n'
table += f"| Detector ban đầu | {round(52*b['dr_before'])} | {100*b['dr_before']:.2f}% | {b['iou_before']:.3f} | — |\n"
for tag in tags:
    m = results[tag]['deployed']
    table += f"| {labels[tag]} | {round(52*m['dr_after'])} | {100*m['dr_after']:.2f}% | {m['iou_after']:.3f} | {m['fixed']} / {m['broken']} |\n"
report = f'''# Báo cáo chạy thử RL tìm tọa độ — Kvasir Capsule

Ngày 15/10/2026 · Thử nghiệm nhỏ · Seed 0

## 1. Đã chạy đúng nhánh nào?

Chạy trực tiếp `vg_fixmiss3.train` và `vg_fixmiss3.rollout` từ commit `664c65c` (13/10/2026). Các file thuật toán gốc được giữ nguyên và đã đối chiếu với Git. Chỉ bổ sung bộ chạy thử và bộ xuất báo cáo riêng; không xóa kiến trúc cũ.

Nhánh này dùng **Double + Dueling DQN**, không phải Rainbow đầy đủ. Agent bắt đầu từ box tốt nhất do Faster R-CNN đề xuất, sau đó chọn trong 23 hành động: dịch trái/phải/lên/xuống, nới hoặc thu từng cạnh, nhảy sang một trong 10 proposal, hoặc STOP. Tối đa 10 bước/ảnh; bước dịch/nới/thu là 12 px trên ảnh 336×336. Đây là RL điều chỉnh tọa độ có hỗ trợ detector, không phải selector chọn frame và cũng không phải tìm box từ đầu mà không cần detector.

Reward mỗi bước chuyển box là `GIoU(box mới, GT) − GIoU(box cũ, GT) − 0,02`; khi STOP hoặc hết lượt, cộng 2 nếu IoU cuối ≥ 0,5. Khi train, điểm xuất phát gồm 50% box detector OOF, 25% GT được làm lệch và 25% proposal khác. Khi test, chỉ khởi tạo từ detector. Đã kiểm tra bỏ GT khỏi dữ liệu suy luận và thu được chính xác cùng chuỗi box.

## 2. Phạm vi thử nghiệm

- 243 frame có GT, thuộc 21 video: train RL 143 frame/12 video; validation 48 frame/4 video; test 52 frame/5 video. Chia theo video, không trộn frame cùng video giữa ba nhóm RL.
- Mỗi video lấy tối đa 12 frame trong đoạn gán nhãn liên tiếp dài nhất, ưu tiên đoạn giữa; không lựa theo chất lượng dự đoán. Một ảnh có nhiều GT được loại trước lấy mẫu vì nhánh hiện tại chỉ xử lý một GT/ảnh.
- Huấn luyện 1 detector chính trên 191 frame không thuộc test và 4 detector OOF, mỗi model 3 epoch. Giữ kiến trúc và resize nội bộ 800 px của code gốc; dùng mixed precision, batch thực 2 tích lũy thành 6 để phù hợp GPU 8 GB.
- Hai cấu hình RL: không dùng thời gian và dùng ±3 frame; mỗi cấu hình 1.000 vòng, lưu mốc 0/250/500/750/1.000. Giữ nguyên hàm train, reward, mạng và hành động gốc. Chưa bật DINOv2 attention, ensemble 4 model RL hay tracking hai lượt.
- Checkpoint/ngưỡng δ được khóa theo validation trước khi đánh giá test: không thời gian chọn vòng 1.000, δ=0,1; ±3 frame chọn vòng 500, δ=0,25. Cả hai đều được validation cho phép hoạt động, không fallback về detector.

## 3. Kết quả

Trên validation, số frame đạt IoU ≥ 0,5 tăng từ 14/48 lên 20/48 khi không dùng thời gian, và 22/48 khi dùng ±3 frame. Tuy nhiên, mức cải thiện không duy trì trên test:

{table}
“Sửa đúng” là chuyển từ IoU < 0,5 sang ≥ 0,5; “làm hỏng” là chiều ngược lại. Đây là tỉ lệ định vị một box trên frame có tổn thương, **không phải mAP**, không đánh giá false positive trên frame bình thường.

**Kết luận:** Trong lần chạy nhỏ này, ±3 frame tốt hơn RL không thời gian nhưng vẫn thấp hơn detector ban đầu. Chưa tái lập được kết quả tốt đã chạy trước đây; không thể lấy kết quả này để kết luận toàn bộ hướng RL thất bại.

## 4. Kết quả thấp ở đâu?

1. **Cải thiện trên validation nhưng làm hỏng box trên video mới.** Bản không thời gian sửa 0 và làm hỏng 12 ca test; bản ±3 frame sửa 3 nhưng làm hỏng 7. Ngưỡng hành động chọn theo validation chưa bảo vệ được các box đúng trên test.
2. **Agent chủ yếu chọn lại proposal, chưa thể hiện khả năng chỉnh tọa độ ổn định.** Trên test, bản ±3 frame thực hiện 14 lần nhảy proposal, không có hành động dịch/nới/thu, và STOP ngay ở 40/52 ảnh. Bản không thời gian có 34 lần nhảy và 10 lần nới cạnh trên; STOP ngay ở 30/52 ảnh. Vì vậy, không nên gọi kết quả hiện tại là agent đã học tìm kiếm tọa độ hiệu quả.
3. **Chất lượng đầu vào và khả năng chọn proposal đều còn hạn chế.** Detector ban đầu chỉ đúng 16/52 ảnh. Nếu dùng GT để chọn proposal tốt nhất trong top-10, có thể đúng 33/52 ảnh; đây chỉ là chỉ số chẩn đoán có dùng đáp án, không phải kết quả mô hình. Agent chưa khai thác được các proposal sẵn có này. Con số 33 không phải giới hạn trên của toàn bộ không gian chỉnh box.
4. **Ngân sách và dữ liệu đã rút gọn đáng kể.** Chỉ 3 epoch detector và 1.000 vòng RL, so với mặc định 20 epoch detector và 12.000 vòng của `vg_fixmiss3`. Các frame gần nhau có tương quan cao; 52 frame test chỉ đến từ 5 video. Đây là những yếu tố có thể góp phần gây kết quả thấp, chưa phải nguyên nhân được chứng minh qua ablation.

Reward có GIoU nên không hoàn toàn bằng 0 khi box chưa chạm GT. Tuy nhiên, thưởng kết thúc theo ngưỡng 0,5 không trực tiếp tối ưu việc bám sát biên tổn thương; STOP khi box đã đủ tốt có thể là hành vi hợp lý. Vấn đề ở lần chạy này là hành động sửa sai gây thiệt hại nhiều hơn lợi ích.

## 5. Đối chiếu và bước tiếp theo

Lần thử trước dùng `rl_localize_grid.py`, không phải nhánh đang báo cáo; không dùng kết quả đó để đại diện cho `vg_fixmiss3`. Lần này đúng hàm gốc nhưng **chưa phải tái lập đầy đủ** thí nghiệm tốt trước đây: khác quy mô mẫu, checkpoint detector, ngân sách train và có thể khác các tùy chọn attention/ensemble. Cần đúng lệnh chạy, checkpoint và danh sách split của lần tốt trước để so sánh ngang bằng.

Ưu tiên tiếp theo là tái lập cấu hình đó trước khi thay thuật toán: giữ một tập test khóa cố định, tăng dữ liệu/epoch detector, sau đó chạy đủ vòng RL; so sánh từng thành phần trên validation. Khi đánh giá chính thức cần chia độc lập đến cấp bệnh nhân nếu có định danh và dùng validation tách biệt ở mọi tầng. Quy trình OOF hiện tại theo repo tạo dự đoán ngoài fold cho từng ảnh, nhưng chưa phải nested validation hoàn toàn: detector sinh đặc trưng cho các fold RL train có thể đã học ảnh thuộc fold RL validation; chuẩn hóa đặc trưng cũng dùng toàn bộ nhóm không-test. Test vẫn được giữ riêng.

## 6. Ảnh đối chiếu

Các ảnh progression dùng cố định một frame giữa mỗi video validation, với δ=0 để thấy hành vi agent ở từng mốc, không phải cấu hình ngưỡng đã chọn để chấm test. Ảnh test lấy frame giữa của cả 5 video, không lựa ca tốt. Xanh là GT; đỏ nét đứt là box dự đoán.

'''
for name, title in figure_info:
    report += f'### {title}\n\n![{title}]({name})\n\n'
report += f'''## Hồ sơ kiểm chứng

- `evidence.json`: danh sách ảnh/split, kết quả, tọa độ, hành động và SHA-256 mã gốc.
- `predictions.csv`: GT và box trước/sau RL trên từng ảnh test; `per_video.csv`: kết quả theo video.
- Checkpoint, log validation và manifest: `{RUN}`.
- Lệnh đánh giá lại: `python run_latest_vg_small.py finalize`; xuất báo cáo: `python report_latest_vg_small.py`, chạy tại thư mục clone `{ROOT}`.
- Nguồn thuật toán: [vg_fixmiss3.py tại commit đã chạy](https://github.com/SonTung2308/Fetal-congetinal-heart-disease/blob/664c65c9979d9232c3fb29b39f9c11d0e50687f3/vg_fixmiss3.py).
'''
(OUT/'report.md').write_text(report, encoding='utf-8')
# Small Markdown renderer for the generated report; embed PNGs to make HTML portable.
lines = report.splitlines(); blocks = []; pos = 0
while pos < len(lines):
    line = lines[pos]
    if not line:
        pos += 1; continue
    if line.startswith('|'):
        rows = []
        while pos < len(lines) and lines[pos].startswith('|'):
            cells = [c.strip() for c in lines[pos].strip('|').split('|')]
            if not all(set(c) <= set('-: ') for c in cells):
                celltag = 'th' if not rows else 'td'
                rows.append('<tr>' + ''.join(f'<{celltag}>{html.escape(c)}</{celltag}>' for c in cells) + '</tr>')
            pos += 1
        blocks.append('<table>' + ''.join(rows) + '</table>'); continue
    if line.startswith('!['):
        name = line.split('](', 1)[1][:-1]
        src = base64.b64encode((OUT/name).read_bytes()).decode()
        blocks.append(f'<img alt="{html.escape(name)}" src="data:image/png;base64,{src}">')
    else:
        level = len(line)-len(line.lstrip('#'))
        tag = f'h{level}' if level else 'p'
        text = html.escape(line[level:].strip())
        import re
        text = re.sub(r'\*\*(.*?)\*\*', r'<strong>\1</strong>', text)
        text = re.sub(r'`(.*?)`', r'<code>\1</code>', text)
        blocks.append(f'<{tag}>{text}</{tag}>')
    pos += 1
style = '''body{max-width:1080px;margin:40px auto;padding:0 26px;font:16px/1.6 Segoe UI,Arial;color:#203248;background:#fafbfd}h1,h2{color:#126878}h2{margin-top:34px;border-bottom:2px solid #cbe5e5}h3{color:#35627b}table{border-collapse:collapse;width:100%;margin:22px 0}td,th{padding:11px;border:1px solid #d2dfe5}th{background:#126878;color:white}tr:nth-child(even){background:#eaf3f7}img{width:100%;height:auto;background:white}code{overflow-wrap:anywhere;font-size:.85em}p{overflow-wrap:anywhere}@media print{body{margin:0;background:white;font-size:11px}img,table{break-inside:avoid}h2,h3{break-after:avoid}}'''
(OUT/'report.html').write_text('<!doctype html><html lang="vi"><meta charset="utf-8"><title>Báo cáo RL Kvasir</title><style>'+style+'</style><body>'+''.join(blocks)+'</body></html>', encoding='utf-8')
print(json.dumps({'output': str(OUT), 'actions': action_summary, 'per_video': per_video}, ensure_ascii=False, indent=2))
