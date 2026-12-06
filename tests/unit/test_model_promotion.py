"""Verificações de promoção e migração de versões já servidas pela API."""
import importlib.util
import io
import json
import os
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

promotion = SimpleNamespace(**runpy.run_path(
    str(Path(__file__).resolve().parents[2] / "scripts" / "promote_model.py")
))
LEGACY = "models:/xgboost_v1/1"
CANDIDATE = "models:/flight-delay/2"
CHAMPION = "models:/flight-delay/1"
RUNTIME = {"GITHUB_SHA": "abc", "IMAGE_ID": "sha256:0123"}


class RegistryError(Exception):
    def __init__(self, code):
        super().__init__(code)
        self.error_code = code


class Page(list):
    token = None


class Registry:
    def __init__(self):
        self.aliases = {"champion": "1", "staging": "2"}
        self.source = SimpleNamespace(status="READY", source="models:/m-001", run_id="run1", model_id="m-001")
        self.imported = Page()
        evidence = {"candidate": CANDIDATE, "reference": CHAMPION, "sha": "abc", "image_id": "sha256:0123"}
        self.tags = {"promotion.staging": json.dumps(evidence)}

    def get_registered_model(self, name):
        return SimpleNamespace(aliases=self.aliases)

    def get_model_version(self, name, version):
        if name == "xgboost_v1":
            return self.source
        return SimpleNamespace(tags=self.tags, status="READY", run_id=f"run{version}")

    def get_model_version_by_alias(self, name, alias):
        return SimpleNamespace(version=self.aliases[alias])

    def search_model_versions(self, query, page_token=None):
        return self.imported

    def create_model_version(self, **fields):
        version = SimpleNamespace(status="READY", version="3", **fields)
        self.imported.append(version)
        return version


def fake_modules(test):
    module = ModuleType("mlflow")
    module.exceptions = ModuleType("mlflow.exceptions")
    module.exceptions.MlflowException = RegistryError
    for key, value in (("mlflow", module), ("mlflow.exceptions", module.exceptions)):
        if key in sys.modules:
            test.addCleanup(sys.modules.__setitem__, key, sys.modules[key])
        else:
            test.addCleanup(sys.modules.pop, key, None)
        sys.modules[key] = value


class RegistryTests(unittest.TestCase):
    def setUp(self):
        self.client = Registry()
        fake_modules(self)

    def test_numeric_candidate_and_alias_rejection(self):
        self.assertEqual(promotion.candidate_uri(self.client, CANDIDATE), CANDIDATE)
        with self.assertRaises(ValueError):
            promotion.candidate_uri(self.client, "models:/flight-delay@staging")

    def test_import_of_legacy_version_is_repeatable_and_keeps_run(self):
        self.assertEqual(promotion.candidate_uri(self.client, LEGACY), "models:/flight-delay/3")
        self.assertEqual(promotion.candidate_uri(self.client, LEGACY), "models:/flight-delay/3")
        self.assertEqual(len(self.client.imported), 1)
        self.assertEqual(self.client.imported[0].run_id, self.client.source.run_id)

    def test_old_production_uri_remains_a_bootstrap_until_first_champion(self):
        self.assertEqual(promotion.resolve(self.client, LEGACY, "production"), CHAMPION)
        self.client.aliases.clear()
        self.assertEqual(promotion.resolve(self.client, LEGACY, "production"), LEGACY)
        self.assertEqual(promotion.resolve(self.client, "", "staging"), "")
        with self.assertRaises(ValueError):
            promotion.resolve(self.client, "", "production")

    def check(self, **changes):
        args = dict(candidate=CANDIDATE, reference=CHAMPION, sha="abc", image_id="sha256:0123",
                    previous_uri=CHAMPION, has_previous=True)
        promotion.check_production(self.client, **(args | changes))

    def test_same_model_reference_and_image_can_proceed(self):
        self.check()

    def test_rejects_another_image_or_live_version(self):
        for changes in ({"sha": "other"}, {"image_id": "sha256:other"}, {"previous_uri": LEGACY}):
            with self.subTest(**changes), self.assertRaises(ValueError):
                self.check(**changes)

    def test_changed_alias_aborts(self):
        self.client.aliases["staging"] = "3"
        with self.assertRaises(ValueError):
            self.check()
        self.client.aliases.update(staging="2", champion="4")
        with self.assertRaises(ValueError):
            self.check()


class RunMetricsTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, RUNTIME))
        self.client = Registry()
        self.runs = {}
        for run_id in ("run1", "run2"):
            self.runs[run_id] = SimpleNamespace(
                info=SimpleNamespace(status="FINISHED"),
                data=SimpleNamespace(
                    metrics={"f1_macro": 0.72, "recall_severe_delay": 0.64},
                    params={"dataset_version": "v1.parquet", "test_rows": "12000"},
                ),
            )
        self.client.get_run = self.runs.__getitem__
        self.metrics = self.runs["run2"].data.metrics

    def compare(self):
        return promotion.compare_metrics(self.client, CANDIDATE, LEGACY)

    def test_equal_metrics_pass_and_keep_run_ids(self):
        result = self.compare()
        self.assertEqual(result["runs"][CANDIDATE]["run_id"], "run2")
        self.assertEqual(result["runs"][LEGACY]["run_id"], "run1")
        self.assertEqual(result["runs"][CANDIDATE]["metrics"], self.metrics)
        self.assertEqual(result["image_id"], RUNTIME["IMAGE_ID"])

    def test_improved_metrics_with_different_datasets_warn(self):
        self.metrics["f1_macro"] = 0.80
        self.runs["run2"].data.params["dataset_version"] = "v2.parquet"
        with patch.object(sys, "stderr", new_callable=io.StringIO) as log:
            result = self.compare()
        self.assertIn("::warning::", log.getvalue())
        self.assertEqual(result["runs"][CANDIDATE]["dataset_version"], "v2.parquet")

    def test_each_metric_can_block_a_regression(self):
        for key in promotion.PROMOTION_METRICS:
            with self.subTest(key=key), patch.dict(self.metrics, {key: 0.5}):
                with self.assertRaisesRegex(ValueError, key):
                    self.compare()

    def test_missing_or_invalid_values_block_either_run(self):
        for run in self.runs.values():
            for value in (None, float("nan"), float("inf"), -0.1, 1.1):
                with self.subTest(value=value), patch.dict(run.data.metrics):
                    if value is None:
                        del run.data.metrics["f1_macro"]
                    else:
                        run.data.metrics["f1_macro"] = value
                    with self.assertRaisesRegex(ValueError, "f1_macro"):
                        self.compare()

    def test_missing_run_or_failed_training_blocks_promotion(self):
        self.runs["run2"].info.status = "FAILED"
        with self.assertRaisesRegex(ValueError, "FAILED"):
            self.compare()
        self.runs["run2"].info.status = "FINISHED"
        self.client.source.run_id = None
        with self.assertRaisesRegex(ValueError, "run associada"):
            self.compare()


@unittest.skipUnless(importlib.util.find_spec("mlflow"), "necessita do MLflow de requirements-api.txt")
class MlflowIntegrationTests(unittest.TestCase):
    def test_sqlite_registry_import_tags_and_promotion(self):
        import mlflow
        import mlflow.sklearn
        import pandas as pd
        from sklearn.dummy import DummyClassifier

        previous_tracking = mlflow.get_tracking_uri()
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, RUNTIME):
            tracking = "sqlite:///" + str(Path(folder) / "mlflow.db")
            mlflow.set_tracking_uri(tracking)
            try:
                client = mlflow.MlflowClient(tracking_uri=tracking)
                exp = client.create_experiment("teste", artifact_location=Path(folder).resolve().as_uri())
                x = pd.DataFrame({"value": [1, 2, 3]})
                with mlflow.start_run(experiment_id=exp):
                    model = DummyClassifier(strategy="constant", constant=0).fit(x, [0, 1, 2])
                    info = mlflow.sklearn.log_model(model, name="pipeline", pip_requirements=[])
                    mlflow.log_metrics({"f1_macro": 0.55, "recall_severe_delay": 0.20})
                    old = mlflow.register_model(info.model_uri, "xgboost_v1")
                old_uri = f"models:/{old.name}/{old.version}"
                uri = promotion.candidate_uri(client, old_uri)
                self.assertEqual(promotion.candidate_uri(client, old_uri), uri)
                self.assertEqual(list(mlflow.pyfunc.load_model(uri).predict(x)), [0, 0, 0])
                evidence = promotion.compare_metrics(client, uri, old_uri)
                self.assertEqual(evidence["runs"][uri]["metrics"]["f1_macro"], 0.55)
                settings = dict(MLFLOW_TRACKING_URI=tracking, MODEL_URI=uri, REFERENCE=old_uri,
                                PREVIOUS="api-prod", PREVIOUS_MODEL_URI=old_uri, EVIDENCE=json.dumps(evidence))
                with patch.dict(os.environ, settings):
                    for action in ("staging", "check-production", "champion"):
                        with patch.object(sys, "argv", ["registry", action]):
                            promotion.main()
                self.assertEqual(promotion.resolve(client, old_uri, "production"), uri)
            finally:
                mlflow.set_tracking_uri(previous_tracking)
