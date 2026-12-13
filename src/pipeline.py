from pathlib import Path
import zipfile,json
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score,roc_auc_score,precision_recall_curve,classification_report,confusion_matrix
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
import joblib
ROOT=Path(__file__).resolve().parents[1]
COLS=dict(zip(['FlightDate','Operating_Airline','Origin','Dest','CRSDepTime','Distance','DepDelay','Cancelled'],['date','carrier','origin','dest','time','distance','delay','cancelled']))
BASE=['distance','hour_sin','hour_cos','day_sin','day_cos']
EXTRA=['congestion','carrier_rate','origin_rate','dest_rate','route_rate']
def read_month(p):
    if p.suffix=='.zip':
        with zipfile.ZipFile(p) as z:
            with z.open(next(n for n in z.namelist() if n.lower().endswith('.csv'))) as f: d=pd.read_csv(f,usecols=lambda c:c.strip() in COLS)
    else: d=pd.read_csv(p,usecols=lambda c:c.strip() in COLS)
    d.columns=d.columns.str.strip(); d=d.rename(columns=COLS); d.date=pd.to_datetime(d.date); return d

def features(d,h):
    d=d.copy(); d['hour']=(d.time//100)%24; a=2*np.pi*(d.hour*60+d.time%100)/1440; d['hour_sin']=np.sin(a); d['hour_cos']=np.cos(a); a=2*np.pi*d.date.dt.dayofweek/7; d['day_sin']=np.sin(a); d['day_cos']=np.cos(a)
    d['congestion']=d.groupby(['date','origin','hour']).time.transform('size'); d['route']=d.origin+'-'+d.dest
    d=d[d.cancelled.eq(0)&d.delay.notna()&d.distance.gt(0)&d.time.between(0,2400)&(d.time%100<60)].copy(); d['target']=d.delay.ge(15).astype('int8')
    for k in ['carrier','origin','dest','route']:
        d[k+'_rate']=d[k].map((h[k]['sum']+4)/(h[k]['count']+20)).fillna(.2) if k in h else .2
    return d

def prepare():
    paths=sorted(list((ROOT/'data/raw').rglob('*.zip')) or list((ROOT/'data/raw').rglob('*.csv')),key=lambda p:int(p.stem.split('_')[-1])); assert len(paths)==12
    h={}; parts=[]; summary=[]
    for m,p in enumerate(paths,1):
        raw=read_month(p); assert raw.date.dt.month.eq(m).all(); d=features(raw,h)
        for k in ['carrier','origin','dest','route']:
            s=d.groupby(k).target.agg(['sum','count']); h[k]=h[k].add(s,fill_value=0) if k in h else s
        summary.append(dict(month=m,flights=len(raw),eligible=len(d),delay_rate=float(d.target.mean()))); print(summary[-1],flush=True)
        if 2<=m<=8: d=d.sample(n=min(100000,len(d)),random_state=42)
        if m>=2:
            x=d[BASE+EXTRA+['target']].astype('float32'); x['month']=m; parts.append(x)
    pd.DataFrame(summary).to_csv(ROOT/'outputs/monthly_summary.csv',index=False)
    return pd.concat(parts,ignore_index=True),h

def run():
    d,h=prepare(); tr=d[d.month<=8]; va=d[d.month.between(9,10)]; te=d[d.month>=11]; results=[]; best=None
    for name,cols,model in [('Logistic regression',BASE,LogisticRegression(max_iter=200)),('XGBoost schedule',BASE,XGBClassifier(n_estimators=80,max_depth=5,n_jobs=2,random_state=42)),('XGBoost enriched',BASE+EXTRA,XGBClassifier(n_estimators=120,max_depth=6,n_jobs=2,random_state=42))]:
        model.fit(tr[cols],tr.target); p=model.predict_proba(va[cols])[:,1]; ap=average_precision_score(va.target,p); results.append(dict(model=name,average_precision=ap,roc_auc=roc_auc_score(va.target,p))); print(results[-1],flush=True)
        if best is None or ap>best[0]: best=(ap,name,cols,model,p)
    _,name,cols,model,p=best; pr,re,th=precision_recall_curve(va.target,p); t=float(th[np.argmax((2*pr*re/np.maximum(pr+re,1e-12))[:-1])]); p=model.predict_proba(te[cols])[:,1]; pred=p>=t
    r=dict(selected=name,threshold=t,train_rows=len(tr),validation_rows=len(va),test_rows=len(te),test_prevalence=float(te.target.mean()),validation=results,test=dict(roc_auc=roc_auc_score(te.target,p),average_precision=average_precision_score(te.target,p),report=classification_report(te.target,pred,output_dict=True),confusion=confusion_matrix(te.target,pred).tolist())); (ROOT/'outputs/results.json').write_text(json.dumps(r,indent=2)); joblib.dump(dict(model=model,columns=cols,threshold=t,history=h),ROOT/'outputs/model.joblib'); print(r,flush=True)
if __name__=='__main__': run()
