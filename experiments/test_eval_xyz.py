"""Synthetic checks only. No measured accuracy is implied."""
import unittest
import numpy as np
import pandas as pd
from eval_xyz import evaluate
class TestSync(unittest.TestCase):
    def setUp(self):
        t=np.arange(240)/240.
        self.r=pd.DataFrame(dict(time_s=t,x_m=t,y_m=1.,z_m=2.,speed_kmh=3.6))
        self.e=self.r.iloc[::8].copy()
    def test_known(self):
        self.e['time_s']+=.001
        self.e['x_m']+=.03;self.e['z_m']-=.04;self.e['speed_kmh']+=7
        m,_=evaluate(self.e,self.r,2)
        self.assertEqual(m['matched'],30); self.assertAlmostEqual(m['mean_m'],.05)
        self.assertAlmostEqual(m['speed_mae_kmh'],7)
        self.assertAlmostEqual(m['max_time_offset_ms'],1)
    def test_reuse(self):
        self.e.iloc[1,0]=.0001
        with self.assertRaises(ValueError):evaluate(self.e,self.r,1)
    def test_shift(self):
        self.e['time_s']+=2
        with self.assertRaises(ValueError):evaluate(self.e,self.r,1)
    def test_missing(self):
        self.e.loc[0,'z_m']=np.nan;self.r.loc[8,'z_m']=np.nan
        m,_=evaluate(self.e,self.r,1)
        self.assertEqual(m['matched'],28)
    def test_empty_speed(self):
        m,_=evaluate(self.e,self.r.drop(columns='speed_kmh'),1)
        self.assertNotIn('speed_mae_kmh',m)
if __name__=='__main__':unittest.main()
