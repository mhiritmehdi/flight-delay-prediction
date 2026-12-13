import unittest
import pandas as pd
from src.pipeline import features
class FeaturesTest(unittest.TestCase):
    def test_schedule_and_history(self):
        d=pd.DataFrame(dict(date=pd.to_datetime(['2024-02-01']*2),carrier=['AA']*2,origin=['JFK']*2,dest=['LAX']*2,time=[800,830],distance=[2475]*2,delay=[20,0],cancelled=[0,1]))
        x=features(d,{})
        self.assertEqual(len(x),1)
        self.assertEqual(x.congestion.iloc[0],2)
        self.assertEqual(x.target.iloc[0],1)
        self.assertEqual(x.carrier_rate.iloc[0],.2)
if __name__=='__main__': unittest.main()
