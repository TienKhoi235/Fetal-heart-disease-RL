"""Scientific plots and portable report from locked grid pilot results."""
from pathlib import Path
from collections import defaultdict,Counter
import base64,html,json,re
import numpy as np
import torch
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from package_paths import EXPERIMENTS, REPORTS, load_manifest

ROOT=Path(__file__).resolve().parent;RUN=EXPERIMENTS/'grid_square_rl_pilot'
OUT=REPORTS/'2026-10-15_kvasir-grid-cells';OUT.mkdir(parents=True,exist_ok=True)
def read(n):return json.loads((RUN/n).read_text(encoding='utf-8'))
r=read('results.json');m=load_manifest(RUN/'manifest.json');items=m['items'];choice=read('locked_choices.json')
state=torch.load(RUN/'grid_state.pt',weights_only=True);heat=state['heat'].numpy()
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})
def iou(a,b):
    a=np.asarray(a);b=np.asarray(b);inter=np.maximum(0,np.minimum(a[...,2:],b[...,2:])-np.maximum(a[...,:2],b[...,:2])).prod(-1)
    return inter/np.maximum(1e-6,(a[...,2:]-a[...,:2]).prod(-1)+(b[...,2:]-b[...,:2]).prod(-1)-inter)
def panel(ax,idx,title,box=None,grid=False,hm=None):
    with Image.open(items[idx]['path']) as im:ax.imshow(im.convert('RGB').resize((336,336)))
    if hm is not None:ax.imshow(hm,extent=(0,336,336,0),vmin=0,vmax=1,cmap='magma',alpha=.7,interpolation='nearest')
    if grid:
        for v in np.arange(0,337,24):ax.axvline(v,color='white',alpha=.35,lw=.5);ax.axhline(v,color='white',alpha=.35,lw=.5)
    for b,c,ls in [(items[idx]['box'],'#26ff79','-')]+([] if box is None else [(box,'#ff4545','--')]):
        x,y,x2,y2=b;ax.add_patch(Rectangle((x,y),x2-x,y2-y,fill=False,ec=c,lw=1.7,ls=ls))
    if box is not None:title+=f"\nIoU {iou(box,items[idx]['box']):.3f}"
    ax.set_title(title,fontsize=9);ax.set_xlim(0,336);ax.set_ylim(336,0);ax.set_xticks([]);ax.set_yticks([])
groups=defaultdict(list)
for j,idx in enumerate(r['indices']):groups[items[idx]['video']].append(j)
selected=[js[len(js)//2] for _,js in sorted(groups.items())]
fig,axes=plt.subplots(5,4,figsize=(13,16))
for row,j in enumerate(selected):
    idx=r['indices'][j]
    panel(axes[row,0],idx,'Lưới 14×14 + GT',grid=True)
    panel(axes[row,1],idx,'Điểm ô dự đoán',hm=heat[idx],grid=True)
    panel(axes[row,2],idx,'Ghép ô → box',r['grid']['boxes'][j])
    panel(axes[row,3],idx,'Sau DQN',r['dqn']['boxes'][j])
    axes[row,0].set_ylabel(items[idx]['filename'],fontsize=7)
fig.suptitle('Lưới ô vuông → bản đồ điểm → box → RL tinh chỉnh\n5 video test; lấy frame giữa mỗi đoạn, không chọn theo chất lượng · GT xanh / dự đoán đỏ',fontsize=12)
fig.tight_layout(rect=(0,0,1,.95));fig.savefig(OUT/'grid_test_examples.png',dpi=130);plt.close(fig)

# Validation progress of the grid network, selected independently of predicted quality.
snaps=[np.load(RUN/f'grid_val_ep{ep:03d}.npz') for ep in [1,10,40,80]]
va=snaps[0]['indices'];vg=defaultdict(list)
for j,i in enumerate(va):vg[items[i]['video']].append(j)
sel=[js[len(js)//2] for _,js in sorted(vg.items())]
fig,axes=plt.subplots(4,4,figsize=(11,11))
for row,j in enumerate(sel):
    for col,(ep,snap) in enumerate(zip([1,10,40,80],snaps)):
        panel(axes[row,col],int(va[j]),f'Epoch {ep}',hm=snap['heat'][j],grid=True)
    axes[row,0].set_ylabel(items[int(va[j])]['filename'],fontsize=7)
fig.suptitle('Bản đồ điểm qua các mốc train — 4 frame validation cố định\nMàu sáng: điểm cao; xanh: GT. Đây là học giám sát theo box, không phải RL.',fontsize=12)
fig.tight_layout(rect=(0,0,1,.94));fig.savefig(OUT/'grid_training_progress.png',dpi=130);plt.close(fig)

tr=np.array(r['dqn']['trajectory']);acts=np.array(r['dqn']['actions']);j=int(np.abs(np.diff(tr,axis=0)).sum(axis=(0,2)).argmax());idx=r['indices'][j]
fig,axes=plt.subplots(1,6,figsize=(15,4))
names=['trái','phải','lên','xuống','nới trái','nới phải','nới trên','nới dưới','thu trái','thu phải','thu trên','thu dưới']
for ax,step in zip(axes,[0,1,2,4,8,12]):
    a=24 if step==0 else int(acts[step-1,j]);label='ban đầu' if step==0 else 'STOP' if a==24 else f'{names[a%12]} {24 if a<12 else 12}px'
    panel(ax,idx,f'Bước {step}: {label}',tr[step,j],grid=True)
fig.suptitle('DQN điều chỉnh tọa độ trên lưới — ca có tổng chuyển động lớn nhất\nVí dụ chẩn đoán, không đại diện cho hiệu quả toàn tập',fontsize=12)
fig.tight_layout(rect=(0,0,1,.8));fig.savefig(OUT/'grid_rl_trajectory.png',dpi=135);plt.close(fig)

# Recompute aggregate results independently of the training metric implementation.
gt=np.array([items[i]['box'] for i in r['indices']]);before=iou(r['grid']['boxes'],gt)
counts={};video_rows=[]
for tag in ['grid','dqn','warm_dqn']:
    v=iou(r[tag]['boxes'],gt);assert int((v>=.5).sum())==r[tag]['test']['hits']
    for vid,js in sorted(groups.items()):video_rows.append({'method':tag,'video':vid,'n':len(js),'hits':int((v[js]>=.5).sum())})
    if tag!='grid':
        ac=np.array(r[tag]['actions']);counts[tag]={'stop_immediately':int((ac[0]==24).sum()),
            'coarse_actions':int((ac<12).sum()),'fine_actions':int(((ac>=12)&(ac<24)).sum())}
class_dist={s:dict(Counter(x['class'] for x in items if (x['split']==1 if s=='test' else x['fold']==0 if s=='validation' else x['split']==0 and x['fold']!=0))) for s in ['train','validation','test']}
evidence={'results':r,'choices':choice,'manifest':m,'protocol':read('protocol.json'),'actions':counts,'classes':class_dist,'per_video':video_rows,'source':read('source.json')}
(OUT/'evidence.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2),encoding='utf-8')
figures=[('grid_test_examples.png','Lưới, điểm ô và box trên test'),('grid_training_progress.png','Bản đồ điểm qua các mốc train'),('grid_rl_trajectory.png','Các bước thay đổi tọa độ của DQN')]
table='| Phương pháp | Box đúng / 52 | Tỉ lệ IoU ≥ 0,5 | IoU TB |\n|---|---:|---:|---:|\n'
for tag,label in [('grid','Lưới, chưa dùng RL'),('dqn','Lưới + Double/Dueling DQN'),('warm_dqn','Học mẫu + DQN, có cơ chế giữ box gốc')]:
    q=r[tag]['test'];table+=f"| {label} | {q['hits']} | {100*q['success']:.2f}% | {q['mean_iou']:.3f} |\n"
diag=r['warm_dqn'].get('last_trained_diagnostic',{}).get('test',{})
text=f'''# Thử nghiệm chia ảnh thành ô vuông để định vị tổn thương

Kvasir Capsule · 15/10/2026 · Thử nghiệm nhỏ, seed 0

## 1. Phương pháp đã triển khai

Ảnh 336×336 được biểu diễn thành **lưới 14×14**, mỗi ô ứng với 24×24 pixel. Dùng ResNet18 tiền huấn luyện ImageNet và giữ cố định để lấy đặc trưng toàn ảnh, sau đó một mạng tích chập học điểm cho từng ô. Mạng vẫn nhìn được ngữ cảnh giữa các ô; không cắt thành 196 ảnh độc lập.

Nhãn của ô bằng tỉ lệ diện tích ô giao với **bounding box GT**. Đây là nhãn phủ box, không phải mask phân đoạn tổn thương: phần mô lành nằm trong GT cũng được tính vào nhãn. Các ô qua ngưỡng được nhóm theo liên thông 4 hướng; chọn nhóm có tổng điểm lớn nhất rồi lấy hình chữ nhật bao quanh. Nếu không ô nào qua ngưỡng, chọn ô có điểm cao nhất. Vì chỉ xuất một box nên chưa giải quyết nhiều tổn thương trong một ảnh.

Tiếp theo, agent **Double + Dueling DQN** tinh chỉnh box bằng 25 hành động: 12 thao tác dịch/nới/thu cạnh ở mức 24 px, 12 thao tác tương tự ở mức 12 px và STOP. Tối đa 12 bước; không nhảy proposal, không gọi Faster R-CNN. Hai mức bước đều có thể được chọn trong một lượt, không bắt buộc tuần tự từ thô sang mịn. Toàn bộ pipeline mới không dùng detector cũ để khởi tạo hay cấp reward.

Reward khi di chuyển: `2 × ΔIoU + 0,5 × ΔGIoU − 0,01`. Khi kết thúc, cộng 2 nếu IoU ≥ 0,5. Nới box ra ngoài GT làm tăng diện tích hợp và có thể giảm IoU/GIoU, qua đó giảm reward; chưa có nhãn mask để phạt chính xác từng pixel mô lành. GT chỉ dùng cho huấn luyện/đánh giá, không dùng để quyết định hành động khi suy luận; đã kiểm chứng điều này bằng cách thay GT bằng NaN và so sánh chuỗi box.

## 2. Thiết lập chạy

- Giữ nguyên 243 ảnh của lượt trước: 143 train/12 video, 48 validation/4 video, 52 test/5 video. Không trộn video giữa các tập. Tất cả ảnh đang xét đều có GT.
- Mạng lưới học 80 epoch; chọn epoch 10 và ngưỡng 0,3 theo validation. Đặc trưng chuẩn hóa chỉ bằng train, không dùng validation/test để học trọng số hay thống kê chuẩn hóa.
- Thử DQN thường 1.500 vòng, và DQN có 400 bước học hành động mẫu trước 1.500 vòng RL. Hành động mẫu được tính từ GT train, nhằm hướng dẫn bước làm tăng IoU/GIoU. Không gọi biến thể này là RL thuần túy.
- Mỗi vòng RL tương tác 64 môi trường; replay và cập nhật Double DQN. Chọn checkpoint/ngưỡng STOP theo số box đúng trên validation, hòa thì theo IoU trung bình. Không có lợi trên validation thì giữ box lưới ban đầu.
- Tập test đã được xem trong các thử nghiệm trước; đây là đánh giá khám phá trên split cố định, chưa phải kiểm định cuối trên một tập hoàn toàn mới. Lượt này không dùng test để chọn checkpoint hay ngưỡng.

## 3. Kết quả

{table}
**RL thường sửa được 1 ca nhưng làm hỏng 3 ca**, nên lợi ròng là −2. Validation tăng từ 10/48 lên 12/48, nhưng test giảm từ 11/52 xuống 9/52. Ngưỡng STOP được chọn là 1,0, tại vòng 1.500.

Trong cấu hình DQN được chọn, agent STOP ngay trên 34/52 ảnh; tổng cộng có 56 hành động mức 24 px và chưa chọn hành động mức 12 px trên test. Như vậy, việc cung cấp hai mức bước chưa đồng nghĩa agent đã học được chiến thuật tinh chỉnh từ thô sang mịn. Chỉ số này là tỉ lệ định vị trên ảnh đã có tổn thương, không phải mAP và chưa đo báo động giả trên ảnh bình thường.

Biến thể học mẫu không vượt lưới trên validation và bị cơ chế kiểm soát loại bỏ. Kết quả 11/52 của pipeline này là do **giữ box lưới, không phải RL cải thiện**. Để chẩn đoán riêng, agent đã học ở mốc cuối khi chạy không cơ chế giữ box, δ=0, chỉ đạt {diag.get('hits')}/52, IoU TB {diag.get('mean_iou',0):.3f}; không dùng kết quả chẩn đoán này để chọn lại mô hình.

Đối chiếu lượt trước trên cùng test: detector ban đầu 16/52; `vg_fixmiss3` có ±3 frame 12/52. Đây chỉ là mốc tham khảo, **không phải ablation công bằng về backbone/ngân sách**: detector cũ dùng ResNet50-FPN tiền huấn luyện COCO và học trên 191 frame không-test; lưới mới dùng ResNet18 ImageNet cố định và chỉ học 143 frame train. So sánh có kiểm soát trong lượt này là lưới đơn thuần với chính lưới đó cộng RL.

## 4. Rút ra được gì?

**Ý tưởng chia ô đã triển khai được, nhưng chưa cho thấy hiệu quả tốt hơn trong lần thử này.** Ưu điểm là nhìn được bản đồ điểm và có tín hiệu giám sát cho từng ô, giảm việc tìm kiếm mù. Hạn chế chính nằm ở cả bản đồ khởi tạo lẫn quyết định tinh chỉnh:

1. Bản đồ lưới mới đúng 11/52 ca test. Nền tảng định vị chưa đủ tốt để RL sửa bằng các bước nhỏ. Mạng lưới ở checkpoint chọn đạt 53/143 ca train, 10/48 validation: chất lượng đầu vào đã hạn chế trước khi thêm RL.
2. GT hình chữ nhật không phân biệt tổn thương với mô lành bên trong box. Với ô 24 px, vùng nhỏ còn bị lượng tử hóa; ghép các ô sai có thể tạo box quá lớn hoặc lệch. Đây là các giới hạn của cách biểu diễn, chưa đo riêng mức ảnh hưởng từng yếu tố.
3. Dữ liệu độc lập ít và lệch thành phần: train không có Polyp/Blood-fresh, nhưng chúng chiếm 24/48 frame validation. Các nhóm test là Erosion, Angiectasia và Foreign body. Chọn tham số trên validation như vậy có thể không đại diện tốt cho test; chưa thể quy toàn bộ sai số cho thuật toán RL.
4. RL cải thiện ngưỡng thành công trên validation nhưng vẫn sửa hỏng box trên test. Học hành động mẫu theo lợi ích một bước cũng chưa chuyển thành chính sách ổn định sau cập nhật Q; cần kiểm tra sâu hơn trước khi kết luận nguyên nhân chính xác của biến thể này.

**Hướng nên làm tiếp:** ưu tiên nâng chất lượng bản đồ ô trước: lấy tập nhỏ nhưng đủ nhóm bệnh ở train/validation, giữ tách video/bệnh nhân; thử đa tỉ lệ 7×7, 14×14, 28×28 và fine-tune encoder có kiểm soát. Sau đó mới đánh giá RL có tăng thêm so với bước ghép ô hay không. Không đổi split/test hiện tại rồi báo như thể kết quả vẫn so sánh trực tiếp được; cần ghi phiên bản thí nghiệm mới. Chưa có bằng chứng phương án này là “tốt nhất”.

## 5. Ảnh minh họa và nguồn tham khảo

Ảnh test lấy frame giữa mỗi đoạn của cả 5 video, không chọn theo kết quả đẹp. GT xanh; box dự đoán đỏ nét đứt. Màu sáng trên bản đồ là điểm ô cao, không phải xác suất đã hiệu chuẩn.

'''
for name,title in figures:text+=f'### {title}\n\n![{title}]({name})\n\n'
text+='''Cơ sở tham khảo: [Active Object Localization with Deep Reinforcement Learning, ICCV 2015](https://openaccess.thecvf.com/content_iccv_2015/html/Caicedo_Active_Object_Localization_ICCV_2015_paper.html) nghiên cứu agent biến đổi box; [Grid R-CNN, CVPR 2019](https://openaccess.thecvf.com/content_CVPR_2019/html/Lu_Grid_R-CNN_CVPR_2019_paper.html) nghiên cứu định vị có hướng dẫn bằng lưới điểm. Bản thử này là thiết kế kết hợp riêng, **không phải triển khai lại Grid R-CNN**; lưới phủ ô ở đây khác lưới điểm định vị của bài báo.

'''
text+=f'''Mã mới: `{ROOT/'grid_square_rl_pilot.py'}`. Checkpoint, log và cấu hình: `{RUN}`. `evidence.json` kèm báo cáo lưu manifest, số liệu, box từng bước, hành động và dấu kiểm mã nguồn. Các file thuật toán cũ không thay đổi.
'''
(OUT/'report.md').write_text(text,encoding='utf-8')
lines=text.splitlines();blocks=[];i=0
def inline(s):
    s=html.escape(s);s=re.sub(r'\*\*(.*?)\*\*',r'<strong>\1</strong>',s);s=re.sub(r'`(.*?)`',r'<code>\1</code>',s)
    return re.sub(r'\[([^\]]+)\]\((https://[^)]+)\)',r'<a href="\2">\1</a>',s)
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
        name=line.split('](',1)[1][:-1];data=base64.b64encode((OUT/name).read_bytes()).decode();blocks.append(f'<img alt="{name}" src="data:image/png;base64,{data}">')
    else:
        level=len(line)-len(line.lstrip('#'));tag=f'h{level}' if level else 'p';blocks.append(f'<{tag}>{inline(line[level:].strip())}</{tag}>')
    i+=1
css='body{max-width:1080px;margin:40px auto;padding:0 25px;font:16px/1.6 Segoe UI,Arial;color:#21354a;background:#fafcfd}h1,h2{color:#126d77}h2{border-bottom:2px solid #cde2e8;margin-top:32px}table{border-collapse:collapse;width:100%;margin:20px 0}td,th{padding:10px;border:1px solid #ccdae4}th{background:#126d77;color:white}tr:nth-child(even){background:#eaf3f6}img{width:100%;height:auto}code{font-size:.85em;overflow-wrap:anywhere}p{overflow-wrap:anywhere}@media print{body{margin:0;font-size:11px}img,table{break-inside:avoid}h2,h3{break-after:avoid}}'
(OUT/'report.html').write_text('<!doctype html><html lang="vi"><meta charset="utf-8"><title>Thử nghiệm RL trên lưới ô vuông</title><style>'+css+'</style><body>'+''.join(blocks)+'</body></html>',encoding='utf-8')
print(json.dumps({'output':str(OUT),'actions':counts,'per_video':video_rows},ensure_ascii=False,indent=2))
