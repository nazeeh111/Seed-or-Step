import copy
import unittest

from verify_choice import inputs, replay


class TestPurchaseAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pilots, runs = inputs()
        cls.pilot = pilots["optdigits"]
        cls.run_record = next(
            z
            for z in runs["optdigits"]
            if z["stream"] == 0 and z["boundary"] == 1 and z["method"] == "learned"
        )

    def test_fresh_prefix_without_the_final_result(self):
        rec = {k: self.run_record[k] for k in ("stream", "boundary", "method", "coins")}
        rec["actions"] = self.run_record["actions"][:5]
        self.assertEqual(replay("optdigits", self.pilot, rec, 5, False), (None, 7, "direct"))
        self.assertEqual(
            replay("optdigits", self.pilot, self.run_record, show=False), (True, 9, None)
        )

    def test_wrong_label_and_wrong_draw(self):
        for j in (1, 4):
            rec = copy.deepcopy(self.run_record)
            rec["actions"][-1][j] += 1
            with self.assertRaises(ValueError):
                replay("optdigits", self.pilot, rec, show=False)
