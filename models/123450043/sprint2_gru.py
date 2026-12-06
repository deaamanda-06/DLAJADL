"""Place in models/123450043. Validation only; never evaluates test."""
import argparse, csv, hashlib, json, random, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from run_blok import GRURegresi, _ke_float, _prediksi, EPOCH, BATCH, LR

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/123450043/sprint2'
MAN=json.loads((ROOT/'data/MANIFEST.json').read_text(encoding='utf-8-sig'))

def load():
    p=ROOT/MAN['dataset_acuan']
    if hashlib.sha256(p.read_bytes()).hexdigest()!=MAN['dataset_npz_sha256']:
        raise ValueError('Hash NPZ berbeda dari MANIFEST')
    with np.load(p) as d:
        x,y,v,z=(_ke_float(d['X_train']),np.asarray(d['y_train'],dtype=np.float32).reshape(-1),_ke_float(d['X_val']),np.asarray(d['y_val'],dtype=np.float32).reshape(-1))
    with (p.parent/'index.csv').open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f); cols=reader.fieldnames or []
        print('Kolom index:',cols)
        rows=list(reader)
    def col(*names):
        return next((n for n in names if n in cols),None)
    split=col('split','subset','partisi'); block=col('ulangan_blok','blok','block'); cond=col('kondisi_no','kondisi','no','condition','condition_id','id_kondisi','kondisi_id'); label=col('tinggi_air_mm','target_mm','label_mm','y_mm','mm','y','target')
    if not cond or not label or not (split or block):
        raise ValueError('Kolom index belum dikenali; kirim header index.csv dan kode pemotong_blok.py')
    rows=[r for r in rows if (r[split].strip().lower() in ('val','validation','validasi') if split else float(r[block])==2)]
    # Index must be written in the same order as X_val. Verify labels and count.
    if len(rows)!=len(z) or not np.allclose([float(r[label].replace(',','.')) for r in rows],z):
        raise ValueError('Urutan/label index tidak cocok dengan y_val; periksa pemotong_blok.py')
    ids=np.array([r[cond] for r in rows]); assert len(np.unique(ids))==25, 'Jumlah kondisi validation bukan 25'
    return x,y,v,z,ids

def mae(y,p,ids):
    errs=[]
    for c in np.unique(ids):
        mask=ids==c
        if not np.allclose(y[mask],y[mask][0]): raise ValueError('Label kondisi tidak konsisten')
        errs.append(abs(float(y[mask][0])-float(p[mask].mean())))
    return float(np.abs(y-p).mean()),float(np.mean(errs))

def augment(x):
    k=int(x.shape[-1]*.1); out=[]
    for im in x:
        shift=random.randint(-k,k)
        a=F.pad(im[None],(k,k,0,0),mode='replicate')[0]
        out.append((a[...,k-shift:k-shift+x.shape[-1]]*random.uniform(.9,1.1)).clamp(0,1))
    return torch.stack(out)

def train(seed,aug,ds):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    x,y,v,z,ids=ds; start=time.perf_counter(); device=torch.device('cpu')
    mu=x.mean(axis=(0,2,3),keepdims=True); sd=x.std(axis=(0,2,3),keepdims=True)+1e-6
    my=float(y.mean()); sy=float(y.std()+1e-6)
    mt=torch.from_numpy(mu); st=torch.from_numpy(sd)
    model=GRURegresi(); opt=torch.optim.Adam(model.parameters(),lr=LR); loss=torch.nn.SmoothL1Loss()
    best=float('inf'); pred=None; state=None
    for ep in range(1,EPOCH+1):
        model.train(); order=np.random.permutation(len(x))
        for i in range(0,len(x),BATCH):
            b=order[i:i+BATCH]; xb=torch.from_numpy(x[b]); xb=augment(xb) if aug else xb
            opt.zero_grad(); loss(model((xb-mt)/st),torch.from_numpy((y[b]-my)/sy)).backward(); opt.step()
        p=_prediksi(model,v,mu,sd,my,sy,device)
        f,c=mae(z,p,ids)
        # Preserve Sprint 1 frame-MAE checkpoint selection for both variants.
        if f<best:
            best=f; pred=p.copy(); state={k:a.clone() for k,a in model.state_dict().items()}; epoch=ep
        if ep==1 or ep%5==0: print(f'S{int(aug)} seed {seed} epoch {ep}: frame={f:.4f} kondisi={c:.4f}',flush=True)
    f,c=mae(z,pred,ids); e=z-pred; denom=float(((z-z.mean())**2).sum())
    h={'model':'rnn','seed':seed,'data_hash':MAN['data_hash'],'perangkat':'cpu laptop','n_val':len(z),'n_test':0,'durasi_detik':round(time.perf_counter()-start,3),'metrik':{'val_mae':f,'val_mae_kondisi':c,'val_rmse':float(np.sqrt((e**2).mean())),'val_r2':1-float((e**2).sum())/denom if denom else 0.},'augmentasi':bool(aug),'epoch_terbaik':epoch}
    folder=OUT/f'S{int(aug)}_seed{seed}'; folder.mkdir(parents=True,exist_ok=True)
    np.save(folder/'pred_val.npy',pred); (folder/'metrics.json').write_text(json.dumps(h,indent=2,allow_nan=False),encoding='utf-8')
    torch.save({'state_dict':state,'mu_x':torch.from_numpy(mu),'sd_x':torch.from_numpy(sd),'mu_y':my,'sd_y':sy},folder/'model.pt')
    return h

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--check',action='store_true'); a=ap.parse_args()
    ds=load(); print('Train:',len(ds[1]),'Val:',len(ds[3]),'Kondisi:',len(np.unique(ds[4])),'Hash:',MAN['data_hash'])
    if a.check:return
    s0=train(1,False,ds); s1=train(1,True,ds); win=min([s0,s1],key=lambda h:h['metrik']['val_mae_kondisi']); aug=win['augmentasi']; final=[win,train(2,aug,ds),train(3,aug,ds)]
    lines=['## Sprint 2 â€” Tugas #21','',f'Data hash: `{MAN["data_hash"]}`. Evaluasi validation saja. Checkpoint dipilih berdasarkan MAE frame seperti Sprint 1; varian augmentasi dipilih berdasarkan MAE kondisi.','', '| Varian | Seed | MAE frame (mm) | MAE kondisi (mm) | Durasi (s) |','|---|---:|---:|---:|---:|']
    def row(h):return f'| S{int(h["augmentasi"])} | {h["seed"]} | {h["metrik"]["val_mae"]:.6f} | {h["metrik"]["val_mae_kondisi"]:.6f} | {h["durasi_detik"]:.3f} |'
    lines += [row(s0),row(s1),'',f'M0/M1 menggunakan prediksi S0 seed 1 yang sama: {s0["metrik"]["val_mae"]:.6f} vs {s0["metrik"]["val_mae_kondisi"]:.6f} mm. Agregasi kondisi menyamakan bobot kondisi.','',f'Varian terpilih S{int(aug)} berdasarkan MAE kondisi validation terendah.','', '| Varian akhir | Seed | MAE frame (mm) | MAE kondisi (mm) | Durasi (s) |','|---|---:|---:|---:|---:|']+[row(h) for h in final]
    for key in ['val_mae','val_mae_kondisi']:
        values=[h['metrik'][key] for h in final]; lines.append(f'\n{key}: {np.mean(values):.6f} Â± {np.std(values,ddof=1):.6f} mm (SD sampel).')
    (OUT/'ringkasan.md').write_text('\n'.join(lines)+'\n',encoding='utf-8'); (OUT/'summary.json').write_text(json.dumps({'ablation':[s0,s1],'final':final},indent=2,allow_nan=False),encoding='utf-8'); print('\n'.join(lines))
if __name__=='__main__':main()

