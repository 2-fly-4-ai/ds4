import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from review_api_pairs import review

class ReviewTests(unittest.TestCase):
    def fixture(self, root, rows=None):
        cfg={"repeats":1,"cases":["code","story"]}
        (root/"run-config.json").write_text(json.dumps(cfg))
        if rows is None:
            rows=[dict(arm=a,repeat=0,case=c,content_sha256="same",tool_sha256="none",
                tool_count=0,finish="length",wall_s=2 if a=="baseline" else 1,
                ttft_s=.5,usage=dict(prompt_tokens=100,completion_tokens=32,total_tokens=132,
                    prompt_tokens_details={"cached_tokens":0}))
                for a in ("auto","baseline") for c in cfg["cases"]]
        (root/"results.json").write_text(json.dumps(rows))
        return rows
    def run_review(self, root):
        with contextlib.redirect_stdout(io.StringIO()): return review(root)
    def test_reversed_order_pass(self):
        with tempfile.TemporaryDirectory() as p:
            root=Path(p);self.fixture(root);r=self.run_review(root)
            self.assertTrue(r["parity"]);self.assertEqual(r["all"]["pairs"],2)
            self.assertEqual(r["all"]["wall_reduction_pct"],50)
    def test_reversed_baseline_divergence_fails(self):
        with tempfile.TemporaryDirectory() as p:
            root=Path(p);rows=self.fixture(root);rows[-1]["content_sha256"]="wrong"
            self.fixture(root,rows)
            with self.assertRaises(SystemExit): self.run_review(root)
            self.assertFalse(json.loads((root/"independent-review.json").read_text())["parity"])
    def test_missing_whole_case_fails(self):
        with tempfile.TemporaryDirectory() as p:
            root=Path(p);rows=self.fixture(root);self.fixture(root,[r for r in rows if r["case"]=="code"])
            with self.assertRaises(ValueError): self.run_review(root)
    def test_duplicate_fails(self):
        with tempfile.TemporaryDirectory() as p:
            root=Path(p);rows=self.fixture(root);self.fixture(root,rows+[copy.deepcopy(rows[0])])
            with self.assertRaises(ValueError): self.run_review(root)
if __name__=="__main__": unittest.main()
