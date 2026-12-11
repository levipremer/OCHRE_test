import sys
from pathlib import Path
import unittest
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'examples/single_home_hems/single_home_hems'))
from measured_playback import remaining_horizon, START, END, SCORE_START, SCORE_END

class PlaybackWindowTests(unittest.TestCase):
    def test_phases(self):
        self.assertEqual(SCORE_START-START, pd.Timedelta('24h'))
        self.assertEqual(SCORE_END-SCORE_START, pd.Timedelta('168h'))
        self.assertEqual(END-SCORE_END, pd.Timedelta('24h'))
    def test_final_horizons(self):
        self.assertEqual(remaining_horizon(END-pd.Timedelta('15min'), pd.Timedelta('8h')), pd.Timedelta('15min'))
        self.assertEqual(remaining_horizon(SCORE_END, pd.Timedelta('8h')), pd.Timedelta('8h'))
        with self.assertRaises(ValueError): remaining_horizon(END, pd.Timedelta('8h'))

if __name__ == '__main__': unittest.main()
