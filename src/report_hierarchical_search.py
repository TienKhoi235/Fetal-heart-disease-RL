"""Report the hierarchical-search pilot, including failed and untrained controls."""
from pathlib import Path
from collections import defaultdict
import base64,html,json,re
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from package_paths import EXPERIMENTS, REPORTS, load_manifest

ROOT=Path(__file__).resolve().parent;RUN=EXPERIMENTS/'hierarchical_grid_search'
OUT=REPORTS/'2026-10-15_kvasir-hierarchical-search';OUT.mkdir(parents=True,exist_ok=True)
def read(n):return json.loads((RUN/n).read_text(encoding='utf-8'))
r=read('results.json');m=load_manifest(RUN/'manifest.json');items=m['items'];ids=r['indices']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})
def iou(a,b):
    a=np.asarray(a);b=np.asarray(b);inter=np.maximum(0,np.minimum(a[...,2:],b[...,2:])-np.maximum(a[...,:2],b[...,:2])).prod(-1)
    return inter/np.maximum(1e-6,(a[...,2:]-a[...,:2]).prod(-1)+(b[...,2:]-b[...,:2]).prod(-1)-inter)
def load(idx):
    with Image.open(items[idx]['path']) as im:return im.convert('RGB').resize((336,336))
def rectangle(ax,b,color,ls='-'):
    x,y,x2,y2=b;ax.add_patch(Rectangle((x,y),x2-x,y2-y,fill=False,ec=color,lw=1.8,ls=ls))
def panel(ax,idx,b,title):
    ax.imshow(load(idx));rectangle(ax,items[idx]['box'],'#26ff79');rectangle(ax,b,'#ff4545','--')
    ax.set_title(f"{title}\nIoU {iou(b,items[idx]['box']):.3f}",fontsize=9)
    ax.set_xlim(0,336);ax.set_ylim(336,0);ax.set_xticks([]);ax.set_yticks([])
groups=defaultdict(list)
for j,i in enumerate(ids):groups[items[i]['video']].append(j)
sel=[js[len(js)//2] for _,js in sorted(groups.items())]
fig,axes=plt.subplots(5,3,figsize=(10,15))
for row,j in enumerate(sel):
    for col,(lab,b) in enumerate([
        ('DQN đã train',r['dqn']['trained_only']['boxes'][-1][j]),
        ('DQN có hướng dẫn',r['guided_dqn']['trained_only']['boxes'][-1][j]),
        ('Cửa sổ tốt nhất nếu biết GT',r['geometry_oracle']['boxes'][j])]):panel(axes[row,col],ids[j],b,lab)
    axes[row,0].set_ylabel(items[ids[j]]['filename'],fontsize=7)
fig.suptitle('5 video test — lấy frame giữa mỗi đoạn, không chọn theo chất lượng\nGT xanh · Cửa sổ đỏ · Cột cuối chỉ là chẩn đoán dùng đáp án, không phải kết quả mô hình',fontsize=12)
fig.tight_layout(rect=(0,0,1,.95));fig.savefig(OUT/'test_boxes.png',dpi=135);plt.close(fig)

# Show actual search behavior even if the validation-chosen threshold suppresses it.
diag=r['guided_dqn']['last_unrestricted'];a=np.asarray(diag['actions']);tr=np.asarray(diag['boxes'])
rank=(a==9).sum(0)*100+(a<9).sum(0);j=int(rank.argmax());idx=ids[j]
steps=[0,1,2,3,6,12]
fig,axes=plt.subplots(2,6,figsize=(16,7))
for col,step in enumerate(steps):
    b=tr[step,j];action=10 if step==0 else int(a[step-1,j])
    lab='Toàn ảnh' if step==0 else 'Quay lại' if action==9 else 'STOP' if action==10 else f'Chọn ô ({action//3+1},{action%3+1})'
    panel(axes[0,col],idx,b,f'Bước {step}: {lab}')
    patch=load(idx).crop(tuple(b)).resize((224,224));ax=axes[1,col];ax.imshow(patch)
    gt=np.array(items[idx]['box']);local=(gt-np.array([b[0],b[1],b[0],b[1]]))/(b[2]-b[0])*224
    rectangle(ax,local,'#26ff79');ax.set_xlim(0,224);ax.set_ylim(224,0);ax.set_xticks([]);ax.set_yticks([])
    ax.set_title(f'Phóng to vùng {b[2]-b[0]:.0f}×{b[3]-b[1]:.0f}px',fontsize=9)
fig.suptitle('Đường tìm kiếm: agent cuối, δ=0, chọn ca có nhiều lần quay lại nhất\nẢnh chẩn đoán hành vi, KHÔNG phải cấu hình đã chọn để báo kết quả test',fontsize=12)
fig.subplots_adjust(left=.02,right=.99,top=.78,bottom=.03,hspace=.4,wspace=.15)
fig.savefig(OUT/'zoom_back_trajectory.png',dpi=135);plt.close(fig)

snapshots=[0,400,900,1400,2400];ss=[np.load(RUN/'guided_dqn'/f'val_{it:04d}.npz') for it in snapshots]
vidx=ss[0]['indices'];vg=defaultdict(list)
for j,i in enumerate(vidx):vg[items[int(i)]['video']].append(j)
vsel=[js[len(js)//2] for _,js in sorted(vg.items())]
fig,axes=plt.subplots(4,5,figsize=(13,11))
for row,j in enumerate(vsel):
    for col,(it,s) in enumerate(zip(snapshots,ss)):
        label='Chưa học' if it==0 else '400 hướng dẫn' if it==400 else f'400 HD + {it-400} RL'
        panel(axes[row,col],int(vidx[j]),s['boxes'][-1,j],label)
    axes[row,0].set_ylabel(items[int(vidx[j])]['filename'],fontsize=7)
fig.suptitle('Cửa sổ tìm được qua các mốc train — 4 frame validation cố định\nTất cả ảnh dùng δ=0 để theo dõi agent, không phải ngưỡng δ=0,5 chọn cuối',fontsize=12)
fig.tight_layout(rect=(0,0,1,.94));fig.savefig(OUT/'training_progress.png',dpi=135);plt.close(fig)

gt=np.array([items[i]['box'] for i in ids]);stats={}
for tag in ['dqn','guided_dqn']:
    v=r[tag]['trained_only'];ac=np.array(v['actions']);q=iou(v['boxes'][-1],gt)
    assert int((q>=.5).sum())==v['test']['hits']
    stats[tag]={'stop_immediately':int((ac[0]==10).sum()),'zooms':int((ac<9).sum()),'backs':int((ac==9).sum())}
area_stats={}
for split in ['train','validation','test']:
    selected=[x for x in items if (x['split']==1 if split=='test' else x['fold']==0 if split=='validation' else x['split']==0 and x['fold']!=0)]
    areas=np.array([(x['box'][2]-x['box'][0])*(x['box'][3]-x['box'][1])/336**2 for x in selected])
    area_stats[split]={'n':len(areas),'mean_box_fraction':float(areas.mean()),'full_image_hits':int((areas>=.5).sum())}
evidence={'results':r,'protocol':read('protocol.json'),'choices':read('locked_choices.json'),'manifest':m,
          'action_stats':stats,'gt_area_stats':area_stats,'source':read('source.json'),
          'trajectory_example':{'filename':items[idx]['filename'],'selection':'most BACK then zoom actions, guided final delta=0'}}
(OUT/'evidence.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2),encoding='utf-8')
table='| Agent đã được huấn luyện | Train | Validation | Test | IoU TB test |\n|---|---:|---:|---:|---:|\n'
for tag,label in [('dqn','Double + Dueling DQN'),('guided_dqn','DQN có hướng dẫn từ GT train')]:
    v=r[tag]['trained_only'];table+=f"| {label} | {v['train']['hits']}/143 | {v['choice']['validation']['hits']}/48 | {v['test']['hits']}/52 | {v['test']['mean_iou']:.3f} |\n"
text=f'''# RL tìm kiếm phân cấp: chọn ô, phóng to và quay lại

Kvasir Capsule · 15/10/2026 · Chạy thử trên tập nhỏ, seed 0

## 1. Đã triển khai

Agent bắt đầu từ **toàn ảnh**, không dùng box Faster R-CNN, bản đồ điểm ô hay detector để khởi tạo. Tại mỗi vùng đang quan sát, agent có 11 hành động: chọn một trong 9 cửa sổ con chồng lấn (3×3), quay về cửa sổ cha (BACK), hoặc STOP. Mỗi vùng con có cạnh bằng một nửa vùng cha; hai vùng con kề nhau chồng lấn 50% cạnh.

Các mức cạnh: **336 → 168 → 84 → 42 → 21 pixel**. Tối đa 4 lần đi sâu, 12 bước tổng cộng. Agent nhớ các vùng đã thăm, không chọn lại cửa sổ con đã thăm; BACK vẫn được phép. Box đầu ra chính là cửa sổ vuông tại lúc STOP/hết bước. Chưa có hồi quy bốn cạnh, chưa xử lý nhiều tổn thương/ảnh.

Mỗi cửa sổ được cắt từ ảnh gốc, lấy mẫu lại thành 112×112 và đưa qua ResNet18 ImageNet giữ cố định. State gồm đặc trưng vùng hiện tại, toàn ảnh, vùng cha, tọa độ, độ sâu, số bước, hành động trước và lịch sử đã thăm. GT không nằm trong state. Để chạy nhanh, đã cache đặc trưng của 1.245 cửa sổ/ảnh; policy chỉ truy cập các vùng trong state. Việc cache toàn bộ cửa sổ khiến thời gian chạy thử này **không chứng minh lợi thế tốc độ của tìm kiếm chủ động**.

## 2. Huấn luyện và reward

- Giữ nguyên 243 ảnh: 143 train/12 video, 48 validation/4 video, 52 test/5 video. Tất cả ảnh có một GT; encoder và thống kê chuẩn hóa không học từ validation/test.
- DQN thường: Double + Dueling DQN, 2.000 vòng, 64 môi trường; không dùng nhãn hành động mẫu.
- DQN có hướng dẫn: thêm 400 cập nhật khởi tạo và một loss phụ trọng số 0,1 trong quá trình RL. Mục tiêu hướng dẫn là giá trị tương lai ước lượng từ các cửa sổ con theo GT **train**. Đây là DQN kết hợp hướng dẫn có giám sát, không phải RL thuần túy hay oracle chính xác cho mọi trạng thái.
- Reward kết thúc: `IoU(box, GT) + 0,5 × [IoU ≥ 0,5]`; trừ 0,01 cho mỗi hành động không phải STOP. Thêm shaping `0,95 × Φ(sau) − Φ(trước)`, với `Φ = 0,2 × GIoU` và Φ trạng thái kết thúc bằng 0. Đã kiểm thử tính triệt tiêu theo chuỗi của thành phần shaping.
- Checkpoint và ngưỡng STOP δ chọn theo validation trước khi chấm test. Đã kiểm tra thay GT bằng NaN khi suy luận vẫn trả đúng cùng chuỗi box.

## 3. Kết quả

Một ca được tính đúng khi box cuối đạt IoU ≥ 0,5.

{table}
**Hai agent đã huấn luyện đều chưa đạt ca đúng nào trên test**, dù bản có hướng dẫn học được nhiều ca train. Đây là thất bại của cấu hình thử hiện tại, không phải bằng chứng mọi phương pháp RL phân cấp đều không khả thi.

Chi tiết chọn checkpoint: quy tắc ban đầu có cả mốc chưa học. Với DQN thường, nó chọn mốc 0, δ=0,5 (13/48 validation, 0/52 test, IoU test 0,066). Vì mốc đó chưa học, bảng trên báo riêng checkpoint tốt nhất trong các mốc **sau cập nhật DQN**, cũng chọn chỉ trên validation: vòng 1.000, δ=0,1. Đây là phân tích bổ sung, không âm thầm thay quy tắc ban đầu. Bản có hướng dẫn chọn 400 bước hướng dẫn + 2.000 vòng DQN, δ=0,5; không có khác biệt giữa hai cách chọn ở bản này.

Các mốc chẩn đoán trên test:

- Giữ nguyên toàn ảnh: 0/52, IoU TB 0,117.
- Policy ngẫu nhiên, một lượt với seed 0: 0/52, IoU TB {r['random']['test']['mean_iou']:.3f}; chỉ là kiểm tra tham khảo, không phải đánh giá ổn định nhiều seed.
- Nếu biết GT và chọn cửa sổ tốt nhất trong toàn bộ 1.245 cửa sổ: **31/52**, IoU TB {r['geometry_oracle']['mean_iou']:.3f}. Đây là giới hạn hình học của tập cửa sổ đã thiết kế, không phải hiệu năng một model triển khai được.
- Lượt lưới ghép ô trước đây đạt 11/52. So sánh này chỉ mang tính tham khảo vì khác biểu diễn, cách huấn luyện và không gian box.

## 4. Vì sao chưa tốt?

**Dừng sớm là hành vi quan sát được rõ nhất.** DQN đã train STOP ngay ở 50/52 ảnh; bản có hướng dẫn STOP ngay ở 47/52 ảnh. Bản có hướng dẫn chỉ có tổng cộng 6 lần zoom và 2 lần BACK trên test. Vì vậy, khả năng phóng to/quay lại có trong thuật toán nhưng chưa được policy tận dụng hiệu quả.

**Validation ưu ái box lớn hơn test.** Diện tích GT trung bình bằng 4,2% ảnh ở train, 33,6% ở validation và 11,7% ở test. Riêng hành động giữ toàn ảnh đã đạt 12/48 ca validation, nhưng 0/52 ca test. Đây là bằng chứng cụ thể cho việc chỉ chọn theo số ca đạt IoU 0,5 trên validation này có thể ưu tiên chiến thuật STOP ở vùng lớn. Chưa đo ablation để tách toàn bộ ảnh hưởng của sai lệch này khỏi lỗi mô hình.

**Không gian box còn quá hạn chế.** Chỉ có hình vuông và vài mức kích thước/vị trí; 21/52 GT test không thể đạt ngưỡng 0,5 với bất kỳ cửa sổ nào. Tuy nhiên, vẫn còn 31 ca có thể đạt về mặt hình học mà agent chưa giải được: không thể quy kết toàn bộ thất bại cho hình vuông.

**Khả năng tổng quát còn yếu.** Bản có hướng dẫn đạt 85/143 trên train nhưng 0/52 test; dữ liệu độc lập chỉ gồm ít video, lớp bệnh và kích thước GT lệch giữa các tập. Backbone cố định, ngân sách ngắn và teacher xấp xỉ là các yếu tố cần kiểm tra tiếp, chưa đủ bằng chứng để khẳng định yếu tố nào chi phối.

## 5. Bước tiếp theo phù hợp

Nếu tiếp tục hướng này, nên sửa hai điểm trước khi tăng số vòng train: (1) tạo phiên bản split nhỏ nhưng cân bằng hơn về nhóm bệnh/kích thước GT, vẫn tách video hoặc bệnh nhân; (2) cho cửa sổ kết thúc có nhiều tỉ lệ rộng/cao hoặc thêm bước hiệu chỉnh bốn cạnh. Giữ một test mới cho đánh giá cuối. Tập test hiện tại đã được xem qua nhiều thử nghiệm, nên số liệu này chỉ là đánh giá khám phá, không phải kiểm định cuối cùng.

## 6. Hình ảnh

GT xanh, cửa sổ dự đoán đỏ nét đứt. Ví dụ test lấy frame giữa mỗi video; ảnh đường đi được chọn riêng để thấy thao tác, không dùng làm bằng chứng về độ chính xác chung.

'''
for name,title in [('test_boxes.png','Box test và giới hạn hình học'),('zoom_back_trajectory.png','Phóng to và quay lại: đường đi thực tế'),('training_progress.png','Box qua các mốc huấn luyện')]:
    text+=f'### {title}\n\n![{title}]({name})\n\n'
text+=f'''Mã mới: `{ROOT/'hierarchical_grid_search.py'}`. Checkpoint, manifest và log: `{RUN}`. Hồ sơ `evidence.json` kèm báo cáo lưu kết quả, hành động, tọa độ mỗi bước và cấu hình. Mã kiến trúc cũ được giữ nguyên.
'''
(OUT/'report.md').write_text(text,encoding='utf-8')
def inline(s):
    s=html.escape(s);s=re.sub(r'\*\*(.*?)\*\*',r'<strong>\1</strong>',s)
    return re.sub(r'`(.*?)`',r'<code>\1</code>',s)
lines=text.splitlines();blocks=[];i=0
while i<len(lines):
    line=lines[i]
    if not line:i+=1;continue
    if line.startswith('|'):
        rows=[]
        while i<len(lines) and lines[i].startswith('|'):
            cells=[c.strip() for c in lines[i].strip('|').split('|')]
            if not all(set(c)<=set('-: ') for c in cells):
                tag='th' if not rows else 'td';rows.append('<tr>'+''.join(f'<{tag}>{inline(c)}</{tag}>' for c in cells)+'</tr>')
            i+=1
        blocks.append('<table>'+''.join(rows)+'</table>');continue
    if line.startswith('!['):
        name=line.split('](',1)[1][:-1];encoded=base64.b64encode((OUT/name).read_bytes()).decode()
        blocks.append(f'<img alt="{name}" src="data:image/png;base64,{encoded}">')
    else:
        level=len(line)-len(line.lstrip('#'));tag=f'h{level}' if level else 'p';blocks.append(f'<{tag}>{inline(line[level:].strip())}</{tag}>')
    i+=1
css='body{max-width:1080px;margin:40px auto;padding:0 25px;font:16px/1.6 Segoe UI,Arial;color:#23354b;background:#fafcfd}h1,h2{color:#126d77}h2{border-bottom:2px solid #cadfe7;margin-top:32px}table{border-collapse:collapse;width:100%;margin:20px 0}td,th{padding:10px;border:1px solid #ccdae4}th{background:#126d77;color:white}tr:nth-child(even){background:#eaf3f6}img{width:100%;height:auto}code,p{overflow-wrap:anywhere}code{font-size:.85em}@media print{body{margin:0;font-size:11px}img,table{break-inside:avoid}h2,h3{break-after:avoid}}'
(OUT/'report.html').write_text('<!doctype html><html lang="vi"><meta charset="utf-8"><title>RL tìm kiếm phân cấp</title><style>'+css+'</style><body>'+''.join(blocks)+'</body></html>',encoding='utf-8')
print(json.dumps({'output':str(OUT),'actions':stats,'areas':area_stats},ensure_ascii=False,indent=2))
