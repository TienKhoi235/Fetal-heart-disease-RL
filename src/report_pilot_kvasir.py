"""Build a portable Markdown/HTML report and scientific bbox overlays from saved predictions."""
from pathlib import Path
import base64
import csv
import html
import hashlib
import importlib.metadata
import json
import shutil
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from package_paths import EXPERIMENTS, REPORTS, load_manifest

ROOT=Path(__file__).resolve().parent
DATA=EXPERIMENTS/'pilot_small_20261015'
OUT=REPORTS/'2026-10-15_kvasir-grid-rainbow-pilot'
OUT.mkdir(parents=True,exist_ok=True)
NAMES={'baseline':'Rainbow lưới (gốc)','dense':'Rainbow + reward bổ sung','dense_demo':'Reward bổ sung + quỹ đạo mẫu'}
METHODS=list(NAMES)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':10})

def load(p):return json.loads((DATA/p).read_text(encoding='utf-8'))
def iou(a,b):
    inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    area=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter
    return inter/area if area>0 else 0.
def quality(b,item):return max(iou(b,g) for g in item['boxes'])
def panel(ax,item,box,title):
    with Image.open(item['path']) as im:ax.imshow(im.convert('RGB'))
    for b in item['boxes']:
        ax.add_patch(Rectangle((b[0],b[1]),b[2]-b[0],b[3]-b[1],fill=False,edgecolor='#25e67b',lw=2.2))
    if box is not None:
        ax.add_patch(Rectangle((box[0],box[1]),box[2]-box[0],box[3]-box[1],fill=False,edgecolor='#ff4966',lw=2.2,linestyle='--'))
    ax.set_title(title,pad=5);ax.axis('off')
def savefig(fig,name):
    fig.savefig(OUT/name,dpi=155,bbox_inches='tight',facecolor='white');plt.close(fig)
def markdown_table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+
                     ['| '+' | '.join(map(str,r))+' |' for r in rows])
def html_table(headers,rows):
    return '<table><thead><tr>'+''.join('<th>'+html.escape(str(x))+'</th>' for x in headers)+'</tr></thead><tbody>'+''.join(
        '<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table>'


def main():
    manifest=load_manifest(DATA/'manifest.json');items=manifest['items'];res=load('final_results.json');locked=load('locked_choices.json')
    prep=load('prepare_metrics.json');history={m:load(f'{m}/training.json') for m in METHODS}
    chosen=locked['selected_method']
    # Illustration membership depends only on video/frame order, never model quality.
    def fixed(split):
        vids=sorted({x['video'] for x in items if x['split']==split})
        chosen_ids=[]
        for v in vids:
            ids=sorted([i for i,x in enumerate(items) if x['split']==split and x['video']==v],key=lambda i:items[i]['frame'])
            chosen_ids.append(ids[len(ids)//2])
        return chosen_ids
    va=fixed('val');te=fixed('test')
    (OUT/'illustration_images.json').write_text(json.dumps({s:[{'index':i,'filename':items[i]['filename'],
        'classes':items[i]['classes']} for i in ids] for s,ids in [('validation',va),('test',te)]},indent=2),encoding='utf-8')
    for method in METHODS:
        checkpoints=[x['episode'] for x in history[method]['curve']]
        fig,axes=plt.subplots(len(va),len(checkpoints),figsize=(12,3.6*len(va)),squeeze=False)
        for c,ep in enumerate(checkpoints):
            p=load(f'{method}/val_ep_{ep:04d}.json');byidx=dict(zip(p['indices'],p['boxes']))
            for r,i in enumerate(va):
                b=byidx[i];panel(axes[r,c],items[i],b,f"{items[i]['classes'][0]}\nEpisode {ep} | IoU {quality(b,items[i]):.3f}")
        fig.suptitle(NAMES[method]+' — cùng ảnh validation qua các mốc train\nGT: xanh lá · Dự đoán: đỏ nét đứt',fontsize=13)
        fig.tight_layout(rect=(0,0,1,.93),h_pad=3);savefig(fig,f'progress_{method}.png')
    fig,axes=plt.subplots(len(te),4,figsize=(12,3.6*len(te)),squeeze=False)
    comparisons=['detector']+METHODS
    for c,method in enumerate(comparisons):
        p=res[method];byidx=dict(zip(p['indices'],p['boxes']))
        for r,i in enumerate(te):
            b=byidx[i];label='Detector tham chiếu' if method=='detector' else NAMES[method]
            panel(axes[r,c],items[i],b,f"{label}\n{items[i]['classes'][0]} | IoU {quality(b,items[i]):.3f}")
    fig.suptitle('Kết quả cuối trên 5 ảnh test cố định, mỗi video một ảnh\nGT: xanh lá · Dự đoán: đỏ nét đứt',fontsize=13)
    fig.tight_layout(rect=(0,0,1,.95),h_pad=3);savefig(fig,'test_comparison.png')
    cp=res[chosen];lookup=dict(zip(cp['indices'],cp['boxes']))
    ranked=sorted(cp['indices'],key=lambda i:quality(lookup[i],items[i]))
    examples=list(reversed(ranked[-2:]))+ranked[:2]
    fig,axes=plt.subplots(1,4,figsize=(12,3.5))
    for k,i in enumerate(examples):
        q=quality(lookup[i],items[i]);tag='IoU cao' if k<2 else 'IoU thấp'
        panel(axes[k],items[i],lookup[i],f'{tag}: {q:.3f}\n'+('Đạt ngưỡng 0,5' if q>=.5 else 'Chưa đạt ngưỡng 0,5'))
    fig.suptitle('Hai trường hợp IoU cao nhất và hai trường hợp thấp nhất — chỉ minh họa',fontsize=12)
    fig.tight_layout(rect=(0,0,1,.90));savefig(fig,'best_worst_examples.png')
    fig,axes=plt.subplots(1,2,figsize=(11,3.7))
    for method,color in zip(METHODS,['#3465b4','#d5761b','#328267']):
        c=history[method]['curve'];x=[v['episode'] for v in c]
        axes[0].plot(x,[v['mean_iou'] for v in c],'-o',label=NAMES[method],color=color)
        axes[1].plot(x,[100*v['success_05'] for v in c],'-o',color=color)
    for ax in axes:ax.set_xlabel('Episode');ax.grid(alpha=.2);ax.set_ylim(bottom=0)
    axes[0].set_ylabel('IoU trung bình — validation');axes[1].set_ylabel('Tỷ lệ tìm đúng @ IoU ≥ 0.5 (%)')
    axes[0].legend(fontsize=8);fig.tight_layout();savefig(fig,'validation_curves.png')
    # Export per-image outputs for review, including failures.
    with (OUT/'test_predictions.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.writer(f);writer.writerow(['method','filename','video','classes','pred_xyxy','gt_boxes','best_iou'])
        for method in comparisons:
            for i,b in zip(res[method]['indices'],res[method]['boxes']):
                writer.writerow([method,items[i]['filename'],items[i]['video'],';'.join(items[i]['classes']),json.dumps(b),json.dumps(items[i]['boxes']),quality(b,items[i])])
    screening_seconds=sum(load(f'screening_1500/{m}/training.json')['seconds'] for m in METHODS
                          if (DATA/f'screening_1500/{m}/training.json').exists())
    total_seconds=prep['seconds']+sum(h['seconds'] for h in history.values())+screening_seconds
    rows=[]
    for method in METHODS:
        r=res[method];m=r['metrics'];rows.append([NAMES[method],r['episode'],f"{r['train_metrics']['mean_iou']:.3f}",
        f"{locked['validation_scores'][method]:.3f}",f"{m['mean_iou']:.3f}",f"{m['hits_05']}/{m['n']} ({100*m['success_05']:.1f}%)"])
    headers=['Phương pháp','Episode chọn','IoU train','IoU val','IoU test','Tìm đúng trên test']
    refrows=[]
    for k,label in [('full_frame','Box phủ toàn ảnh'),('train_median_box','Box trung vị từ train'),('detector','Faster R-CNN tham chiếu')]:
        m=res[k]['metrics'];refrows.append([label,f"{m['mean_iou']:.3f}",f"{100*m['success_05']:.1f}%"])
    refrows.insert(0,['Chọn ô ngẫu nhiên (20 lượt/ảnh)',f"{res['random']['mean_iou']:.3f}",f"{100*res['random']['success_05']:.1f}%"])
    selected=res[chosen]['metrics'];base=res['baseline']['metrics'];diff=selected['mean_iou']-base['mean_iou']
    if chosen=='baseline':
        conclusion='Validation chọn lại cấu hình gốc. Trong pilot này, hai biến thể mới chưa tạo được lợi ích đủ rõ để thay cấu hình đang có.'
    elif 0<diff<.01:
        conclusion=f"Validation chọn “{NAMES[chosen]}”. IoU test tăng từ {base['mean_iou']:.3f} lên {selected['mean_iou']:.3f}, "
        conclusion+=f"nhưng số ảnh tìm đúng là {selected['hits_05']}/{selected['n']} so với {base['hits_05']}/{base['n']} của cấu hình gốc. Chênh lệch nhỏ này chưa cho thấy lợi ích thuyết phục."
    elif diff>0:
        conclusion=f"Validation chọn “{NAMES[chosen]}”. Trên test, IoU tăng {diff:.3f} so với cấu hình gốc; đây là tín hiệu tích cực của pilot, cần kiểm tra tiếp trên nhiều video và dữ liệu lớn hơn."
    else:
        conclusion=f"Validation chọn “{NAMES[chosen]}”, nhưng IoU test {selected['mean_iou']:.3f} không vượt cấu hình gốc ({base['mean_iou']:.3f}). Cải thiện trên validation chưa chuyển sang các video test."
    if selected['success_05']<.5:
        conclusion+=' Tỷ lệ tìm đúng còn dưới 50%, nên chưa thể gọi kết quả hiện tại là tốt.'
    scope=(f"Thử nghiệm nhanh trên {len(items)} ảnh có box, thuộc 21 video Kvasir Capsule: "
           f"156 ảnh/13 video train, 36 ảnh/3 video validation và 59 ảnh/5 video test. "
           f"Lấy tối đa 12 ảnh/video, phân bổ theo nhóm nhãn và vị trí trong video; các video không giao nhau giữa ba tập. "
           f"Seed = 0. Tổng thời gian chuẩn bị mô hình và train ba cấu hình: khoảng {total_seconds/60:.1f} phút (không tính cài môi trường).")
    setup=("Dùng Grid-attention Rainbow DQN trong `rl_localize_grid.py`: lưới 6×6, agent chọn một ô hoặc STOP, tối đa 9 ô; "
           "box đầu ra là hình chữ nhật bao các ô đã chọn. Rainbow gồm Double DQN, Dueling, PER, n-step, Noisy Nets và C51. "
           "Mỗi cấu hình chạy 6.000 episode, lưu mốc 0/2.000/4.000/6.000. Lượt thăm dò 1.500 episode trước đó còn dừng sớm, "
           "nên tăng ngân sách đồng đều cho cả ba cấu hình dựa trên validation; chưa mở test. Replay bắt đầu cập nhật sau 256 transition, batch 32. "
           "Cùng một backbone ResNet50-FPN được fine-tune bằng Faster R-CNN trong 5 epoch trên tập train; chọn backbone bằng validation. "
           "RL chỉ lấy feature ảnh, không nhận box đề xuất từ detector. Vì backbone đã được huấn luyện với GT, đây không phải hệ thống hoàn toàn học từ reward.")
    methodtext=("Cấu hình gốc: +1 khi chọn ô có ≥30% diện tích nằm trong GT; −0,5 cho ô nền; cuối lượt cộng 5×IoU. "
                "Biến thể reward bổ sung cộng thêm 2×ΔIoU, trừ 0,02 mỗi bước và phạt phần diện tích nền tăng thêm trong box (chuẩn hóa theo diện tích ảnh). "
                f"Biến thể quỹ đạo mẫu dùng cùng reward bổ sung, nạp {history['dense_demo']['demo_transitions']} transition mẫu tạo từ GT train vào replay, "
                "rồi cập nhật 100 batch trước khi chạy RL; vì vậy biến thể này có thêm chi phí và hướng dẫn từ GT, không phải so sánh ngang tuyệt đối về số lần cập nhật.")
    protocol=("Tính IoU với GT; nếu một ảnh có nhiều GT, lấy IoU lớn nhất. “Tìm đúng” là tỷ lệ ảnh có IoU ≥0,5, không phải mAP hay recall tất cả tổn thương. "
              "Chọn checkpoint và phương pháp theo IoU validation, khóa lựa chọn trước khi đánh giá test. Episode 0 là đối chứng chưa học và cũng được ghi nhận nếu train không cải thiện. "
              "Suy luận không đọc GT; nhãn test chỉ dùng để chấm điểm và vẽ đối chiếu. Box vượt biên được cắt về kích thước 336×336; nhãn cùng ảnh được gom lại.")
    limitations=("Pilot chỉ có ít ảnh mỗi video và chỉ chứa ảnh có GT, nên chưa đo được báo động giả trên ảnh bình thường hoặc hiệu quả trên video dài. "
                 "Backbone chỉ train 5 epoch và RL chỉ 6.000 episode; không tương đương cấu hình đầy đủ trong repo. "
                 "Test chỉ có Angiectasia, Erosion, Erythema, Foreign Body và Lymphangiectasia; chưa có Polyp, Ulcer hoặc các nhóm Blood. "
                 "Lưới 6×6 giới hạn độ chính xác biên box; chọn thêm một ô sai có thể kéo box bao ra cả nền. "
                 "Ba video validation và năm video test cũng chưa đủ để kết luận ổn định. Không có checkpoint/báo cáo kết quả cũ trong bản Git được clone, "
                 "nên pilot này chưa xác nhận đã tái lập kết quả tốt mà người dùng từng quan sát.")
    oracle=res['oracle_grid']['metrics']
    gridnote=f"Đối chiếu hình học dùng GT để chọn box tốt nhất trên lưới: IoU {oracle['mean_iou']:.3f}, tìm đúng {oracle['hits_05']}/{oracle['n']} ảnh ({100*oracle['success_05']:.1f}%). "
    gridnote+=f"Như vậy {oracle['n']-oracle['hits_05']} ảnh test không thể đạt ngưỡng 0,5 với dạng box theo lưới 6×6, dù agent chọn ô tối ưu. Đây là trần biểu diễn của lưới, không phải kết quả dự đoán của mô hình."
    def positive_cells(item):
        cover=np.zeros((6,6))
        for g in item['boxes']:
            for r in range(6):
                for c in range(6):
                    overlap=max(0,min((c+1)*56,g[2])-max(c*56,g[0]))*max(0,min((r+1)*56,g[3])-max(r*56,g[1]))/(56*56)
                    cover[r,c]=max(cover[r,c],overlap)
        return int((cover>=.3).sum())
    zero={s:sum(positive_cells(x)==0 for x in items if x['split']==s) for s in ['train','val','test']}
    avg_steps=float(np.mean([len(t) for t in res[chosen]['trajectories']]))
    one_cell=sum(sum(z['action']<36 for z in t)==1 for t in res[chosen]['trajectories'])
    diagnostic=(f"Kiểm tra reward: {zero['train']}/156 ảnh train và {zero['val']}/36 ảnh validation không có ô nào đạt ngưỡng phủ GT 30%; "
                "ở các ảnh này, thành phần reward chọn ô gốc luôn là −0,5, dù một ô có thể chứa tổn thương nhỏ (reward tổng còn có phần IoU). "
                f"Trên test, phương pháp được chọn đi trung bình {avg_steps:.1f} bước và kết thúc với đúng một ô ở {one_cell}/59 ảnh. "
                "Các con số này giúp kiểm tra hiện tượng dừng sớm và ảnh hưởng của độ thô lưới, nhưng chưa chứng minh một nguyên nhân duy nhất.")
    det=res['detector']['metrics'];train_iou=res[chosen]['train_metrics']['mean_iou']
    max_video_hits=max(round(v['success_05']*v['n']) for v in selected['per_video'].values())
    diagnostic+=f" IoU train của phương pháp này là {train_iou:.3f}, so với {selected['mean_iou']:.3f} trên test; {max_video_hits}/{selected['hits_05']} ảnh tìm đúng tập trung ở một video. "
    diagnostic+=f"Detector tham chiếu đạt IoU {det['mean_iou']:.3f}, tìm đúng {det['hits_05']}/{det['n']} ảnh, cao hơn nhánh RL trong cùng pilot."
    save_diagnostics={'zero_positive_cells':zero,'selected_mean_test_steps':avg_steps,'selected_single_cell_test_images':one_cell}
    (OUT/'diagnostics.json').write_text(json.dumps(save_diagnostics,indent=2),encoding='utf-8')
    nextstep=("Giữ checkpoint được chọn bằng validation để làm mốc. Bước tiếp theo là chạy lại đúng lệnh/checkpoint từng cho kết quả tốt, "
              "sau đó tăng số ảnh/video và thử lưới mịn hơn hoặc tinh chỉnh biên box. Chỉ giữ phương pháp mới nếu cải thiện lặp lại trên video chưa thấy; "
              "chưa cần chuyển sang tìm nhiều box ở giai đoạn này.")
    sections=[('1. Phạm vi thử nghiệm',scope),('2. Thuật toán và các biến thể',setup+'\n\n'+methodtext),
              ('3. Cách đánh giá',protocol),('5. Nhận xét',conclusion+'\n\n'+diagnostic+'\n\n'+limitations+'\n\n'+gridnote),('6. Hướng tiếp theo',nextstep)]
    md='# BÁO CÁO THỬ NGHIỆM NHỎ — RL TÌM BOX TRÊN KVASIR CAPSULE\n\nNgày chạy: 15/10/2026. Bản mã nguồn: `664c65c`.\n\n'
    for title,body in sections[:3]:md+=f'## {title}\n\n{body}\n\n'
    md+='## 4. Kết quả\n\n'+markdown_table(headers,rows)+'\n\nCác đối chứng cùng tập test:\n\n'+markdown_table(['Đối chứng','IoU test','Tìm đúng @0,5'],refrows)+'\n\n'
    md+='![Đường học validation](validation_curves.png)\n\n'
    md+=f'### Box tìm được qua các mốc train — {NAMES[chosen]}\n\nCùng ba ảnh validation cố định, mỗi video một ảnh. GT màu xanh; dự đoán màu đỏ nét đứt. Ảnh được chọn theo vị trí thời gian, không theo kết quả tốt/xấu.\n\n![Box qua các mốc](progress_{chosen}.png)\n\n'
    md+='### Đối chiếu trên video test\n\nMỗi video lấy một ảnh cố định theo vị trí thời gian; hiển thị cả trường hợp thất bại.\n\n![So sánh test](test_comparison.png)\n\n'
    md+='![Hai trường hợp IoU cao nhất và thấp nhất](best_worst_examples.png)\n\nHình trên chọn theo IoU để minh họa hai đầu phân bố, không đại diện cho tỷ lệ thành công chung.\n\n'
    for title,body in sections[3:]:md+=f'## {title}\n\n{body}\n\n'
    md+='## Tệp kèm theo\n\n'+''.join(f'- [Ảnh tiến trình: {NAMES[m]}](progress_{m}.png)\n' for m in METHODS)
    md+='- [Dự đoán toàn bộ ảnh test](test_predictions.csv)\n- [Kết quả chi tiết](final_results.json)\n- [Danh sách ảnh và split](manifest.json)\n\n'
    md+='Mã thử nghiệm thêm: `pilot_kvasir_rl.py`, `report_pilot_kvasir.py`. Các file huấn luyện gốc được giữ nguyên.\n'
    (OUT/'report.md').write_text(md,encoding='utf-8')
    def p(body):return ''.join('<p>'+html.escape(s)+'</p>' for s in body.split('\n\n'))
    def image(name,caption):
        b64=base64.b64encode((OUT/name).read_bytes()).decode()
        return f'<figure><img src="data:image/png;base64,{b64}"><figcaption>{html.escape(caption)}</figcaption></figure>'
    body='<h1>RL tìm bounding box<br>Thử nghiệm nhỏ trên Kvasir Capsule</h1><p class="subtitle">15/10/2026 · 251 ảnh · 21 video · Seed 0 · Commit 664c65c</p>'
    for title,text in sections[:3]:body+='<h2>'+title+'</h2>'+p(text)
    body+='<h2>4. Kết quả</h2>'+html_table(headers,rows)+'<p>Các đối chứng trên cùng tập test:</p>'+html_table(['Đối chứng','IoU test','Tìm đúng @0,5'],refrows)
    body+=image('validation_curves.png','Theo dõi trên validation; không dùng đường cong test để chọn mô hình.')
    body+='<h3>Box tìm được qua các mốc train</h3>'+image(f'progress_{chosen}.png',NAMES[chosen]+': cùng ba ảnh validation; GT xanh lá, dự đoán đỏ nét đứt. Chọn ảnh theo vị trí thời gian, không theo chất lượng dự đoán.')
    body+='<h3>Đối chiếu kết quả test</h3>'+image('test_comparison.png','Năm ảnh test cố định, mỗi video một ảnh; bao gồm cả trường hợp thất bại.')
    body+=image('best_worst_examples.png','Chọn theo IoU để minh họa hai đầu phân bố; không đại diện cho tỷ lệ thành công chung.')
    for title,text in sections[3:]:body+='<h2>'+title+'</h2>'+p(text)
    body+='<h2>Phụ lục: tiến trình của cả ba cấu hình</h2>'
    for m in METHODS:body+=image(f'progress_{m}.png',NAMES[m])
    style='body{font-family:Segoe UI,Arial,sans-serif;color:#22334a;max-width:1050px;margin:40px auto;padding:0 28px;line-height:1.65}h1{font-size:32px;line-height:1.25;color:#17486c}h2{font-size:22px;border-bottom:2px solid #dbe8f0;padding-bottom:8px;margin-top:30px}h3{font-size:18px}p.subtitle{color:#5d7486}table{border-collapse:collapse;width:100%;font-size:14px}th{background:#17486c;color:white;text-align:left}th,td{padding:9px 10px;border:1px solid #dce4ea}tr:nth-child(even){background:#f2f6f9}img{width:100%;height:auto}figure{margin:24px 0}figcaption{font-size:13px;color:#5d7486}@media print{body{margin:0;max-width:none}figure{break-inside:avoid}h2,h3{break-after:avoid}}'
    (OUT/'report.html').write_text('<!doctype html><html lang="vi"><meta charset="utf-8"><title>Báo cáo RL Kvasir — pilot nhỏ</title><style>'+style+'</style><body>'+body+'</body></html>',encoding='utf-8')
    for name in ['manifest.json','final_results.json','locked_choices.json','prepare_metrics.json']:
        shutil.copy2(DATA/name,OUT/name)
    for m in METHODS:shutil.copy2(DATA/m/'training.json',OUT/f'training_{m}.json')
    versions={name:importlib.metadata.version(name) for name in ['torch','torchvision','numpy','Pillow','h5py','matplotlib']}
    source_hashes={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
                   for name in ['rl_localize_grid.py','pilot_kvasir_rl.py','report_pilot_kvasir.py']}
    (OUT/'reproducibility.json').write_text(json.dumps({'versions':versions,'source_sha256':source_hashes,
        'gpu':prep['gpu'],'seed':0},indent=2),encoding='utf-8')
    shutil.copy2(ROOT/'pilot_kvasir_rl.md',OUT/'rerun.md')
    print('REPORT',OUT)
    print('SELECTED',chosen, 'TEST',selected)

if __name__=='__main__':main()
