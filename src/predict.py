"""Score a hypothetical future flight using the saved model and historical rates."""
import argparse
import joblib
import numpy as np
import pandas as pd
from src.pipeline import ROOT

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ['date','carrier','origin','dest']: p.add_argument('--'+key,required=True)
    p.add_argument('--time',type=int,required=True); p.add_argument('--distance',type=float,required=True); p.add_argument('--congestion',type=int,required=True,help='Scheduled departures at origin in the same hour, including this flight')
    a=p.parse_args(); date=pd.Timestamp(a.date)
    if date<pd.Timestamp('2025-01-01') or not 0<=a.time<=2400 or a.time%100>=60 or not np.isfinite(a.distance) or a.distance<=0 or a.congestion<1: p.error('Invalid input or date before 2025')
    b=joblib.load(ROOT/'outputs/model.joblib'); angle=2*np.pi*((a.time//100)%24*60+a.time%100)/1440; day=2*np.pi*date.dayofweek/7
    x=dict(distance=a.distance,hour_sin=np.sin(angle),hour_cos=np.cos(angle),day_sin=np.sin(day),day_cos=np.cos(day),congestion=a.congestion)
    for k,v in dict(carrier=a.carrier,origin=a.origin,dest=a.dest,route=a.origin+'-'+a.dest).items():
        h=b['history'][k]; x[k+'_rate']=float((h.loc[v,'sum']+4)/(h.loc[v,'count']+20)) if v in h.index else .2
    score=float(b['model'].predict_proba(pd.DataFrame([x])[b['columns']])[0,1]); print(f'Delay score: {score:.4f}; predicted delayed: {score>=b["threshold"]}')
if __name__=='__main__': main()
