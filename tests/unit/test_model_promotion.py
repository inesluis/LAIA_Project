import json
import os
import runpy
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

promotion = SimpleNamespace(**runpy.run_path(
    str(Path(__file__).resolve().parents[2] / "scripts" / "promote_model.py")
))


class Registry:
    def __init__(self):
        self.aliases = {"champion": "1", "staging": "2"}
        self.evidence = {"candidate": "2", "reference": "1", "sha": "abc"}

    def get_registered_model(self, name):
        return SimpleNamespace(aliases=self.aliases)

    def get_model_version(self, name, version):
        return SimpleNamespace(tags={"promotion.staging": json.dumps(self.evidence)})


class PromotionTests(unittest.TestCase):
    def setUp(self):
        self.client = Registry()

    def check(self, previous="models:/xgboost_v1/1"):
        promotion.check_production(self.client, "xgboost_v1", "2", "1", "abc", previous, True)

    def test_code_release_pins_champion_even_with_a_bootstrap_uri(self):
        uri = "models:/xgboost_v1/8"
        self.assertEqual(promotion.resolve(self.client, uri, "production"), "models:/xgboost_v1/1")
        self.client.aliases.clear()
        self.assertEqual(promotion.resolve(self.client, uri, "production"), uri)

    def test_staged_candidate_can_be_deployed(self):
        self.check()

    def test_actual_production_version_must_match_reference(self):
        with self.assertRaises(ValueError):
            self.check("models:/xgboost_v1/3")

    def test_changed_staging_or_image_blocks_release(self):
        self.client.evidence["sha"] = "other"
        with self.assertRaises(ValueError):
            self.check()
        self.client.evidence["sha"] = "abc"
        self.client.aliases["staging"] = "4"
        with self.assertRaises(ValueError):
            self.check()

    def test_metrics_gate_on_same_flights(self):
        flight = {"FL_DATE": "2023-03-01", "ORIGIN": "JFK", "DEST": "LAX",
                  "OP_UNIQUE_CARRIER": "AA", "CRS_DEP_TIME": 830, "CRS_ARR_TIME": 1145}
        labels = ["on_time", "moderate_delay", "severe_delay"]
        raw = "".join(json.dumps({"flight": dict(flight, DISTANCE=i), "label": label}) + "\n"
                      for i, label in enumerate(labels, 1))
        mlflow = ModuleType("mlflow")
        mlflow.pyfunc = ModuleType("mlflow.pyfunc")
        good = SimpleNamespace(predict=lambda frame: frame["DISTANCE"] - 1)
        poor = SimpleNamespace(predict=lambda frame: [0] * len(frame))
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, GITHUB_SHA="abc"), \
                patch.dict("sys.modules", {"mlflow": mlflow, "mlflow.pyfunc": mlflow.pyfunc}):
            data = Path(folder) / "flights.jsonl"
            data.write_text(raw, encoding="utf-8")
            mlflow.pyfunc.load_model = lambda uri: good
            result = promotion.validation("xgboost_v1", "2", "1", data)
            self.assertEqual(result["metrics"]["2"], {"f1_macro": 1.0, "recall_severe_delay": 1.0})
            self.assertEqual(result["rows"], 3)
            mlflow.pyfunc.load_model = lambda uri: poor if uri.endswith("/2") else good
            with self.assertRaisesRegex(ValueError, "regrediu"):
                promotion.validation("xgboost_v1", "2", "1", data)
