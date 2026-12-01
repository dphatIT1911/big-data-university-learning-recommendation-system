from pathlib import Path
import sys, os, subprocess, threading, queue, traceback, json, hashlib, time, math
import tkinter as tk
from tkinter import ttk, messagebox
ROOT=Path(__file__).resolve().parent
PKG=ROOT/'V2_Demo_Package'; DATA=PKG/'data'
LOG=ROOT/'demo.log'
MODELS=['TemporalMetadata','CoreLite','CoreV2','CoreV1']
TASKS={'Repeat + Novel':'all','Novel Only':'novel'}
BASE={'Random':'random','Popularity':'pop','WeightedPopularity':'weighted_pop','ItemKNN':'itemknn','SVD':'svd','ALS':'als','BPR':'bpr','Decay7':'decay7','Decay2':'decay2','Decay1':'decay1'}

def calculate(ids, truth, k):
    hits=[int(i in truth) for i in ids[:k]]; n=len(truth)
    ideal=sum(1/math.log2(j+2) for j in range(min(k,n)))
    return [sum(hits)/k,sum(hits)/n if n else 0,sum(h/math.log2(j+2) for j,h in enumerate(hits))/ideal if ideal else 0]

def verify_model(path,spec,lgb):
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    if digest!=spec['sha256']: raise ValueError('SHA-256 model không khớp manifest')
    model=lgb.Booster(model_file=str(path))
    if model.feature_name()!=spec['features']: raise ValueError('Feature schema không khớp manifest')
    return model,digest

def rank(model,features,names,np):
    x=features[names].to_numpy(dtype=np.float32)
    if not np.isfinite(x).all(): raise ValueError('Đặc trưng không hữu hạn')
    ids=features.item_id.to_numpy(); scores=model.predict(x,num_threads=2) if len(x) else np.empty(0)
    order=np.lexsort((ids,-scores))
    return ids[order],scores[order]

def main():
    root=tk.Tk(); root.title('BigData | Demo dự đoán thật'); root.geometry('1160x790'); root.minsize(900,650); root.configure(bg='#f4f6f9')
    style=ttk.Style(root); style.theme_use('clam'); style.configure('TFrame',background='#f4f6f9'); style.configure('TLabel',background='#f4f6f9',font=('Segoe UI',10)); style.configure('TButton',font=('Segoe UI',10),padding=7); style.configure('Treeview',font=('Segoe UI',10),rowheight=25); style.configure('Treeview.Heading',font=('Segoe UI',10,'bold')); style.configure('TCombobox',padding=4); style.configure('TNotebook.Tab',padding=[14,8]); style.configure('Run.TButton',background='#1d4ed8',foreground='white'); style.map('Run.TButton',background=[('active','#1743b8')])
    title=tk.Label(root,text='HỆ THỐNG GỢI Ý TÀI NGUYÊN HỌC TẬP',font=('Segoe UI',17,'bold'),bg='#142b48',fg='white',anchor='w',padx=20,pady=14); title.pack(fill='x')
    status=tk.StringVar(value='Đang kiểm tra môi trường…'); ttk.Label(root,textvariable=status,padding=12).pack(fill='x')
    events=queue.Queue(); body=ttk.Frame(root,padding=14); body.pack(fill='both',expand=True)
    def fail():
        err=traceback.format_exc(); LOG.write_text(err,encoding='utf-8'); events.put(('error',err))
    def startup():
        try:
            if not (DATA/'live_cases.parquet').exists(): raise FileNotFoundError('Thiếu V2_Demo_Package/data. Hãy giải nén toàn bộ ZIP.')
            # Install only after explicit consent, in isolated venv, not global Python.
            try:
                import numpy as np, pandas as pd, pyarrow, lightgbm as lgb
            except ImportError:
                events.put(('install',None)); return
            summary=json.loads((PKG/'verification/export_summary.json').read_text())
            if summary['status']!='PASS': raise ValueError('Gói nguồn chưa đạt kiểm chứng')
            live=pd.read_parquet(DATA/'live_cases.parquet'); metrics=pd.read_parquet(DATA/'user_metrics.parquet'); metrics=metrics.merge(live,on=['task','context_id','user_id'],validate='many_to_one'); students=pd.read_parquet(DATA/'students.parquet'); resources=pd.read_parquet(DATA/'resources.parquet'); manifest=json.loads((PKG/'config/frozen_model_manifest.json').read_text())
            events.put(('ready',(np,pd,lgb,live,metrics,students,resources,manifest,summary)))
        except Exception: fail()
    def install():
        try:
            status_text='Đang cài thư viện trong môi trường riêng (cần Internet)…'; events.put(('status',status_text))
            venv=ROOT/'.venv'; flags=getattr(subprocess,'CREATE_NO_WINDOW',0)
            base=Path(sys.executable); base=base.with_name('python.exe') if base.name.lower()=='pythonw.exe' else base
            with LOG.open('w',encoding='utf-8') as out:
                if not (venv/'Scripts/python.exe').exists(): subprocess.run([str(base),'-m','venv',str(venv)],check=True,stdout=out,stderr=subprocess.STDOUT,creationflags=flags)
                exe=venv/'Scripts/python.exe'; subprocess.run([str(exe),'-m','pip','install','-r',str(ROOT/'requirements.txt')],check=True,stdout=out,stderr=subprocess.STDOUT,creationflags=flags)
            events.put(('restart',str(venv/'Scripts/pythonw.exe')))
        except Exception:
            with LOG.open('a',encoding='utf-8') as f:f.write(traceback.format_exc())
            events.put(('error','Cài đặt thất bại. Xem demo.log.'))
    def poll():
        try:
            while True:
                kind,payload=events.get_nowait()
                if kind=='error': status.set('Có lỗi — xem demo.log'); messagebox.showerror('Lỗi',payload[-1800:]+'\n\n'+str(LOG))
                elif kind=='status':status.set(payload)
                elif kind=='install':
                    if messagebox.askyesno('Cài đặt lần đầu','Thiếu thư viện Python. Cài vào .venv riêng của demo? Cần Internet.'): threading.Thread(target=install,daemon=True).start()
                    else:status.set('Chưa cài thư viện. Mở lại file để thử lại.')
                elif kind=='restart': subprocess.Popen([payload,str(Path(__file__).resolve())],cwd=str(ROOT)); root.destroy(); return
                elif kind=='ready': build(*payload)
                elif kind=='result': show(*payload)
                elif kind=='runerror': recover(); status.set('Dự đoán thất bại'); messagebox.showerror('Lỗi dự đoán',payload)
        except queue.Empty:pass
        root.after(100,poll)
    def table(parent,cols):
        frame=ttk.Frame(parent); frame.pack(fill='both',expand=True); tree=ttk.Treeview(frame,columns=cols,show='headings'); scroll=ttk.Scrollbar(frame,orient='vertical',command=tree.yview); tree.configure(yscrollcommand=scroll.set); scroll.pack(side='right',fill='y'); tree.pack(side='left',fill='both',expand=True)
        for c in cols:tree.heading(c,text=c);tree.column(c,width=110,anchor='center')
        tree.tag_configure('hit',foreground='#166534',background='#e8f6ee');tree.tag_configure('miss',foreground='#991b1b',background='#fceeee');return tree
    def fill(tree,rows):
        tree.delete(*tree.get_children())
        for vals,tag in rows:tree.insert('','end',values=vals,tags=(tag,) if tag else ())
    def build(np,pd,lgb,live,metrics,students,resources,manifest,summary):
        nonlocal runbtn,show,recover
        status.set(f'Dữ liệu P5.2 đã nạp • {len(live)} ngữ cảnh có đặc trưng • Chọn trường hợp rồi chạy mô hình')
        lookup=resources.set_index('item_id'); controls=ttk.Frame(body);controls.pack(fill='x'); vars={}; boxes={}
        defs=[('Giao thức',list(TASKS)),('Mô hình',MODELS+list(BASE)),('Top-K',['5','10','20']),('Sắp xếp theo',['NDCG','Precision','Recall']),('Trường hợp',['Tốt nhất → Xấu nhất','Xấu nhất → Tốt nhất','Ngẫu nhiên','Theo ID'])]
        for i,(label,opts) in enumerate(defs):
            f=ttk.Frame(controls);f.grid(row=0,column=i,sticky='ew',padx=4); controls.columnconfigure(i,weight=1); ttk.Label(f,text=label).pack(anchor='w');v=tk.StringVar(value=opts[0]);vars[label]=v;b=ttk.Combobox(f,textvariable=v,values=opts,state='readonly',width=19);b.pack(fill='x');boxes[label]=b
        vars['Top-K'].set('10'); row=ttk.Frame(body);row.pack(fill='x',pady=10);ttk.Label(row,text='Sinh viên / ngữ cảnh:').pack(side='left'); choice=ttk.Combobox(row,state='readonly',width=65);choice.pack(side='left',fill='x',expand=True,padx=8);runbtn=ttk.Button(row,text='Chạy dự đoán',style='Run.TButton');runbtn.pack(side='right')
        cards=ttk.Frame(body);cards.pack(fill='x',pady=5);vals=[]
        for label in ['Dự đoán trúng','Precision','Recall','NDCG']:
            f=tk.Frame(cards,bg='white',highlightbackground='#d9e1ed',highlightthickness=1);f.pack(side='left',fill='x',expand=True,padx=4);tk.Label(f,text=label,bg='white',fg='#52647a',font=('Segoe UI',10)).pack(pady=(7,0));v=tk.StringVar(value='—');vals.append(v);tk.Label(f,textvariable=v,bg='white',fg='#174a87',font=('Segoe UI',19,'bold')).pack(pady=(0,7))
        note=tk.StringVar(value='');ttk.Label(body,textvariable=note,wraplength=1050).pack(fill='x',pady=6)
        tabs=ttk.Notebook(body);tabs.pack(fill='both',expand=True); frames=[]
        for label in ['Gợi ý Top-K','Lịch sử học tập','Tài nguyên thực tế','Kiểm chứng','So sánh P5']:
            f=ttk.Frame(tabs,padding=6);tabs.add(f,text=label);frames.append(f)
        pt=table(frames[0],['Hạng','ID tài nguyên','Loại','Điểm model','Repeat / Novel','Kết quả']); ht=table(frames[1],['Ngày','ID tài nguyên','Loại','Click']);gt=table(frames[2],['ID tài nguyên','Loại','Trong Top-K']); vt=table(frames[3],['Kiểm tra','Giá trị']);vt.column('Giá trị',width=680,anchor='w');ct=table(frames[4],['Mô hình','Precision','Recall','NDCG'])
        rows=[]; busy=False
        def refresh(*_):
            nonlocal rows
            t=TASKS[vars['Giao thức'].get()]; m=vars['Mô hình'].get(); k=int(vars['Top-K'].get()); metric=vars['Sắp xếp theo'].get()+f'@{k}'; order=vars['Trường hợp'].get();q=metrics[(metrics.task==t)&(metrics.model==m)&(metrics.truth_count>0)]
            if order.startswith('Tốt') or order.startswith('Xấu'):q=q.sort_values([metric,'context_id','user_id'],ascending=[order.startswith('Xấu'),True,True])
            elif order=='Ngẫu nhiên':q=q.sample(frac=1,random_state=42)
            else:q=q.sort_values(['context_id','user_id'])
            rows=list(q.to_dict('records'));choice['values']=[f"SV {r['user_id']} | Context {r['context_id']} | {metric}: {r[metric]:.2%}" for r in rows];choice.set('');
            if rows:choice.current(0)
            clear()
        def clear(*_):
            for v in vals:v.set('—')
            for tr in [pt,ht,gt,vt,ct]:fill(tr,[])
            note.set('Sắp xếp theo chỉ số P5 đã biết, chỉ trong tập có đặc trưng live. Nhấn Chạy dự đoán để tính mới.');runbtn.configure(state='normal' if rows and not busy else 'disabled')
        def resource(i):
            if i in lookup.index:
                r=lookup.loc[i];return str(r.id_site),str(r.activity_type)
            return str(i),'Không rõ'
        def work(r,k):
            try:
                t,m,c,u=r['task'],r['model'],int(r['context_id']),int(r['user_id']); f=[('context_id','=',c),('user_id','=',u)]; tf=f+[('task','=',t)]
                hist=pd.read_parquet(DATA/'history.parquet',filters=f); features=pd.read_parquet(DATA/f'candidate_features_{t}.parquet',filters=f); truth=set(pd.read_parquet(DATA/'ground_truth.parquet',filters=tf).item_id); saved=pd.read_parquet(DATA/'predictions.parquet',filters=tf+[('model','=',m)]).sort_values('rank'); student=students[(students.task==t)&(students.context_id==c)&(students.user_id==u)].iloc[0]
                if len(features)!=r['candidates'] or len(truth)!=r['truth_count'] or not truth:raise ValueError('Số ứng viên hoặc Ground Truth không khớp P5')
                if hist.empty or hist.time.max()>student.history_max or student.history_max>=student.test_min:raise ValueError('Lịch sử không hợp lệ')
                seen=set(hist.item_id)
                if t=='novel' and (seen&truth or seen&set(features.item_id)):raise ValueError('Giao thức Novel không hợp lệ')
                start=time.perf_counter()
                if m in BASE:
                    digest='Không áp dụng (baseline)'; names=[BASE[m]]; ids=features.item_id.to_numpy(); scores=features[names[0]].to_numpy(); order=np.lexsort((ids,-scores));ids,scores=ids[order],scores[order];source='Đặc trưng baseline: '+names[0]
                else:
                    model,digest=verify_model(PKG/'models'/f'{t}_{m}.txt',manifest[t][m],lgb);names=model.feature_name();ids,scores=rank(model,features,names,np);source=f'{t}_{m}.txt'
                ms=(time.perf_counter()-start)*1000; current=calculate(ids,truth,k); ref=[r[f'{x}@{k}'] for x in ['Precision','Recall','NDCG']]; diff=max(abs(a-b) for a,b in zip(current,ref));same=list(ids[:20])==saved.item_id.tolist();comp=metrics[(metrics.task==t)&(metrics.context_id==c)&(metrics.user_id==u)]
                events.put(('result',(r,k,hist,truth,seen,ids,scores,current,ref,diff,same,source,digest,names,ms,student,comp)))
            except Exception:
                err=traceback.format_exc();LOG.write_text(err,encoding='utf-8');events.put(('runerror',err[-1600:]))
        def run():
            nonlocal busy
            i=choice.current()
            if i<0:return
            busy=True;runbtn.configure(state='disabled');choice.configure(state='disabled');[b.configure(state='disabled') for b in boxes.values()]; status.set('Đang đọc dữ liệu, tính điểm và kiểm chứng…');threading.Thread(target=work,args=(rows[i],int(vars['Top-K'].get())),daemon=True).start()
        def result(r,k,hist,truth,seen,ids,scores,current,ref,diff,same,source,digest,names,ms,student,comp):
            nonlocal busy
            busy=False;runbtn.configure(state='normal');choice.configure(state='readonly');[b.configure(state='readonly') for b in boxes.values()]; status.set('Đã chạy dự đoán trực tiếp' if r['model'] not in BASE else 'Đã xếp hạng baseline từ đặc trưng'); hits=sum(i in truth for i in ids[:k]);vals[0].set(f'{hits}/{k}');[v.set(f'{x:.2%}') for v,x in zip(vals[1:],current)];note.set(f"SV {r['user_id']} • {len(ids)} ứng viên • {len(truth)} tài nguyên thực tế • {'PASS' if diff<=1e-7 and same else 'FAIL'} đối chiếu P5/P5.2")
            fill(pt,[((j+1,*resource(i),f'{s:.6f}','Repeat' if i in seen else 'Novel','Trúng' if i in truth else 'Không trúng'),'hit' if i in truth else 'miss') for j,(i,s) in enumerate(zip(ids[:k],scores[:k]))]);fill(ht,[((int(x.time),*resource(x.item_id),int(x.weight)),None) for x in hist.sort_values('time',ascending=False).itertuples()]);fill(gt,[((*resource(i),'Có' if i in ids[:k] else 'Không'),'hit' if i in ids[:k] else None) for i in sorted(truth)])
            evidence=[('Nguồn','V2_Demo_Package / data / candidate_features_'+r['task']+'.parquet'),('Model / baseline',source),('SHA-256',digest),('Số đặc trưng',len(names)),('Ngày cuối lịch sử',student.history_max),('Ngày đầu Test',student.test_min),('Thời gian nạp model + xếp hạng',f'{ms:.1f} ms'),('Sai lệch chỉ số P5',f'{diff:.3g} (ngưỡng 1e-7)'),('Top-20 so với P5.2','PASS' if same else 'FAIL'),('Kết quả','PASS' if diff<=1e-7 and same else 'FAIL')]+[(f'{x}@{k}',f'Tính mới {a:.6%} | P5 {b:.6%}') for x,a,b in zip(['Precision','Recall','NDCG'],current,ref)]
            fill(vt,[(v,None) for v in evidence]);fill(ct,[((x['model'],*[f"{x[f'{m}@{k}']:.2%}" for m in ['Precision','Recall','NDCG']]),None) for x in comp.sort_values(f'NDCG@{k}',ascending=False).to_dict('records')]);tabs.select(0)
        def unlock():
            nonlocal busy
            busy=False;runbtn.configure(state='normal');choice.configure(state='readonly');[b.configure(state='readonly') for b in boxes.values()]
        recover=unlock;show=result;runbtn.configure(command=run);choice.bind('<<ComboboxSelected>>',clear)
        for b in boxes.values():b.bind('<<ComboboxSelected>>',refresh)
        refresh()
    runbtn=None;show=None;recover=None
    # Reuse environment on subsequent double clicks.
    vpy=ROOT/'.venv/Scripts/pythonw.exe'
    if vpy.exists() and Path(sys.prefix).resolve()!=(ROOT/'.venv').resolve():
        subprocess.Popen([str(vpy),str(Path(__file__).resolve())],cwd=str(ROOT));root.destroy();return
    threading.Thread(target=startup,daemon=True).start();root.after(100,poll);root.mainloop()
if __name__=='__main__':main()
