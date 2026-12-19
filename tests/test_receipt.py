"""The pedagogical replay deliberately uses no numerical dependencies."""

import copy
import json
import unittest
from pathlib import Path

import verify


class Receipt(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw, cls.sha = verify.load("lymph")
        cls.n = json.loads(
            (Path(__file__).resolve().parents[1] / "data/live_manifest.json").read_text()
        )["lymph"]["validation"]

    def test_disclosure_cut(self):
        self.assertEqual(
            self.sha, "de65782666e6f9cb78591af5a0288b8fb74ca638040420865f0f5215050f1508"
        )
        partial = copy.deepcopy(self.raw)
        partial["events"] = partial["events"][:28]
        partial["origin"] = partial["origin"][:28]
        partial["plans"] = partial["plans"][:4]
        partial.pop("result")
        a = verify.replay("lymph", partial, self.n, through=28)
        self.assertEqual(a["status"], "unresolved")
        self.assertLess(a["upward_wealth"], 40.0)
        b = verify.replay("lymph", self.raw, self.n)
        self.assertEqual((b["status"], b["extended"]), ("superior", 21))
        self.assertGreater(b["upward_wealth"], 40.0)
        self.assertLess(b["last_upward_if_loss_tie_win"][1], 40.0)

    def test_payments(self):
        for field in ("events", "plans", "origin"):
            bad = copy.deepcopy(self.raw)
            if field == "events":
                bad[field][0][3] += 1
            elif field == "plans":
                bad[field][0][2] -= 1
            else:
                bad[field][6].extend([37, 0])
            with self.assertRaises(ValueError):
                verify.replay("lymph", bad, self.n)
