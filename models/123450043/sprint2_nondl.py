"""Sprint 2 #23: N0 vs N1, validation only, same frozen dataset as GRU."""
import csv, hashlib, json, time
from pathlib import Path
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results' / 'baseline_nondl_sprint2'

def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def canonical_index_hash(path):
    import csv
    import json
    import hashlib

    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    records = [
        {
            "kondisi_no": int(r["kondisi_no"]),
            "blok": int(r["blok"]),
            "split": r["split"],
            "berkas": r["berkas"],
            "tinggi_air_mm": float(r["tinggi_air_mm"]),
        }
        for r in rows
    ]

    raw = json.dumps(
        records,
        sort_keys=True,
        separators=(",", ":")
    ).encode("utf-8")

    return hashlib.sha256(raw).hexdigest()


def load():
    man = json.loads((ROOT/'data/MANIFEST.json').read_text(encoding='utf-8-sig'))
    p = ROOT/man['dataset_acuan']
    idx = p.parent/'index.csv'
    for path, key in [(p,'dataset_npz_sha256'),(idx,'index_sha256')]:
        if (canonical_index_hash(path) if path.suffix == ".csv" else hashlib.sha256(path.read_bytes()).hexdigest()) != man[key]:
            raise ValueError(f'Hash mismatch: {path}')
    with np.load(p, allow_pickle=False) as d:
        x,y,v,z = [np.asarray(d[k], dtype=np.float32) for k in ('X_train','y_train','X_val','y_val')]
    y,z = y.ravel(),z.ravel()
    with idx.open(encoding='utf-8-sig',newline='') as f:
        rows = list(csv.DictReader(f))
    ids = []
    for split, labels, block in [('train',y,1),('val',z,2)]:
        rr = [r for r in rows if r['split'].lower().strip()==split]
        if len(rr)!=len(labels) or any(int(r['blok'])!=block for r in rr):
            raise ValueError('Split index mismatch')
        if not np.allclose([float(r['tinggi_air_mm'].replace(',','.')) for r in rr],labels):
            raise ValueError('Label order mismatch')
        ii = np.array([r['blok']+':'+r['kondisi_no'] for r in rr])
        if len(np.unique(ii))!=25: raise ValueError('Expected 25 conditions per split')
        ids.append(ii)
    if any(not np.isfinite(a).all() for a in (x,y,v,z)): raise ValueError('Nonfinite data')
    if x.shape!=(125,3,224,224) or v.shape!=(123,3,224,224): raise ValueError('Unexpected dataset shape')
    return man,x,y,v,z,ids[1]

def profile(x):
    # RGB luminance then horizontal average, preserving vertical position.
    return (0.299*x[:,0]+0.587*x[:,1]+0.114*x[:,2]).mean(axis=2)

def features(p, variant):
    if variant=='N0':
        # Strongest absolute contrast between adjacent image rows.
        return (np.argmax(np.abs(np.diff(p,axis=1)),axis=1)+0.5).reshape(-1,1)
    return p

def run(variant,seed,tr,y,va,z,ids,man):
    start=time.perf_counter()
    a,b=features(tr,variant),features(va,variant)
    model=LinearRegression() if variant=='N0' else RandomForestRegressor(n_estimators=100,random_state=seed,n_jobs=1,min_samples_leaf=1)
    model.fit(a,y); pred=model.predict(b)
    errs=[]
    for k in np.unique(ids):
        mask=ids==k
        if not np.allclose(z[mask],z[mask][0]): raise ValueError('Inconsistent condition label')
        errs.append(abs(float(z[mask][0])-float(pred[mask].mean())))
    h=dict(model='baseline',variant=variant,seed=seed,data_hash=man['data_hash'],perangkat='cpu laptop',n_val=len(z),n_test=0,durasi_detik=round(time.perf_counter()-start,6),metrik=dict(val_mae=float(mean_absolute_error(z,pred)),val_mae_kondisi=float(np.mean(errs)),val_rmse=float(np.sqrt(mean_squared_error(z,pred))),val_r2=float(r2_score(z,pred))))
    folder=OUT/f'{variant}_seed{seed}'; folder.mkdir(parents=True,exist_ok=True)
    np.save(folder/'pred_val.npy',pred); write_json(folder/'metrics.json',h)
    print(variant,seed,h['metrik'],flush=True)
    return h

def main():
    man,x,y,v,z,ids=load(); tr,va=profile(x),profile(v)
    print('Hash:',man['data_hash'],'Train:',len(y),'Val:',len(z),'Conditions:',len(np.unique(ids)))
    n0=run('N0',1,tr,y,va,z,ids,man); n1=run('N1',1,tr,y,va,z,ids,man)
    win=min([n0,n1],key=lambda h:h['metrik']['val_mae_kondisi']); variant=win['variant']
    final=[win]+[run(variant,s,tr,y,va,z,ids,man) for s in (2,3)]
    stats={k:dict(mean=float(np.mean([h['metrik'][k] for h in final])),sd=float(np.std([h['metrik'][k] for h in final],ddof=1))) for k in ('val_mae','val_mae_kondisi')}
    lines=['## Sprint 2 - Tugas #23','',f'Data hash: `{man["data_hash"]}`. Validation only; test tidak dievaluasi.','N0: posisi kontras maksimum + regresi linear. N1: profil kecerahan 224 baris + Random Forest (100 pohon).','', '| Varian | Seed | MAE frame (mm) | MAE kondisi (mm) | RMSE (mm) | R2 |','|---|---:|---:|---:|---:|---:|']
    def row(h):
        m=h['metrik']; return f'| {h["variant"]} | {h["seed"]} | {m["val_mae"]:.6f} | {m["val_mae_kondisi"]:.6f} | {m["val_rmse"]:.6f} | {m["val_r2"]:.6f} |'
    lines += [row(n0),row(n1),'',f'Konfigurasi terpilih: {variant}, berdasarkan MAE kondisi validation terendah.','', '| Varian akhir | Seed | MAE frame (mm) | MAE kondisi (mm) | RMSE (mm) | R2 |','|---|---:|---:|---:|---:|---:|']+[row(h) for h in final]
    for k,s in stats.items(): lines.append(f'\n{k}: {s["mean"]:.6f} +/- {s["sd"]:.6f} mm (SD sampel).')
    lines += ['', 'N0 dapat keliru memilih tepi kertas skala atau wadah bening, bukan permukaan air. Perbandingan N0/N1 mengubah fitur sekaligus estimator, sehingga tidak mengisolasi kontribusi masing-masing. N0 deterministik; bila terpilih, seed tidak mengubah hasil.']
    write_json(OUT/'summary.json',dict(ablation=[n0,n1],final=final,statistik=stats))
    # Canonical metrics in a dedicated non-DL folder; preserve existing team baseline.
    write_json(OUT/'metrics.json',final[-1]); np.save(OUT/'pred_val.npy',np.load(OUT/f'{variant}_seed3'/'pred_val.npy'))
    (OUT/'ringkasan.md').write_text('\n'.join(lines)+'\n',encoding='utf-8'); print('\n'.join(lines))
if __name__=='__main__': main()
