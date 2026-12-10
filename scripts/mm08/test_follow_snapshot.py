"""The original dispatcher can exit before the independent evaluations and uploads."""
import unittest
from unittest.mock import patch
from scripts.mm08 import follow

class LiveState(unittest.TestCase):
    def test_closed_queue_does_not_override_later_charges(self):
        old = {"at":"19:40:22","paid":{"G2":{"paid":86}},"gpu":{"used_MiB":1134,"utilization":0}}
        current = {"at":"20:24:17","roles":{"G2":{"paid":401,"steps":4001},"warp":{"paid":2,"steps":20}},"active":{}}
        with patch.object(follow,"read",return_value=current), patch.object(follow,"gpu",return_value={"used_MiB":0,"utilization":0}), patch.object(follow,"ints",side_effect=[{"usage_usec":1_000_000},{"usage_usec":1_500_000}]), patch.object(follow.time,"sleep"), patch.object(follow.time,"monotonic",side_effect=[1.,3.]):
            x=follow.publication_snapshot(old)
        self.assertEqual(x["native_decisions"],401)
        self.assertEqual(x["native_substeps"],4001)
        self.assertEqual(x["paid"]["warp"]["paid"],2)
        self.assertEqual(x["gpu"]["used_MiB"],0)
        self.assertEqual(x["cpu_cores"],.25)
        self.assertEqual(x["ledger_at"],current["at"])
        self.assertEqual(x["queue_at"],old["at"])
    def test_missing_resource_sample_does_not_reuse_old_values(self):
        old={"at":"old","gpu":{"used_MiB":90,"utilization":3}}
        with patch.object(follow,"read",return_value={"roles":{},"at":"new","active":{}}), patch.object(follow,"gpu",side_effect=OSError()), patch.object(follow,"ints",side_effect=OSError()):
            x=follow.publication_snapshot(old)
        self.assertIsNone(x["gpu"])
        self.assertIsNone(x["cpu_cores"])
        self.assertEqual(x["native_decisions"],0)
if __name__=="__main__":unittest.main()
