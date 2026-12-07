"""A política de staging é exercitada sem acesso à VM1."""

import unittest
from types import SimpleNamespace as Obj
from unittest.mock import Mock

from flight_delay.staging import confirm, select


class Page(list):
    token = None


class StagingTests(unittest.TestCase):
    def setUp(self):
        self.client = Mock()
        self.aliases = {"champion": "1"}
        self.client.get_registered_model.return_value = Obj(aliases=self.aliases)
        self.runs = {}
        self.page = Page()
        self.client.get_run.side_effect = self.runs.__getitem__
        self.client.search_model_versions.return_value = self.page
        self.client.get_model_version.side_effect = lambda name, n: self.page[int(n) - 1]
        self.add(0.60, 0.40)

    def add(self, f1, recall, dataset="v1", rows="100"):
        number = str(len(self.page) + 1)
        self.page.append(Obj(version=number, run_id=number, status="READY"))
        self.runs[number] = Obj(
            info=Obj(status="FINISHED", lifecycle_stage="active"),
            data=Obj(metrics={"f1_macro": f1, "recall_severe_delay": recall},
                     params={"dataset_version": dataset, "test_rows": rows}),
        )

    def choose(self):
        return select(self.client, "models:/xgboost_v1/1")

    def test_first_deploy_and_confirmation_are_separate(self):
        self.add(0.61, 0.4)
        uri = self.choose()
        self.assertEqual(uri, "models:/xgboost_v1/2")
        self.client.search_model_versions.assert_called_once_with("name = 'xgboost_v1'", page_token=None)
        self.client.set_registered_model_alias.assert_not_called()
        confirm(self.client, uri)
        self.client.set_registered_model_alias.assert_called_once_with("xgboost_v1", "staging", "2")

    def test_tie_or_regression_keeps_current(self):
        self.add(0.60, 0.40)
        self.add(0.85, 0.39)
        self.add(0.59, 0.90)
        self.assertEqual(self.choose(), "models:/xgboost_v1/1")

    def test_existing_staging_takes_precedence_over_initial_and_champion(self):
        self.add(0.64, 0.58)
        self.add(0.70, 0.53)
        self.aliases["staging"] = "2"
        self.assertEqual(self.choose(), "models:/xgboost_v1/2")
        self.assertEqual(select(self.client, "models:/xgboost_v1@staging"), "models:/xgboost_v1/2")

    def test_recall_alone_can_improve(self):
        self.add(0.60, 0.45)
        self.assertEqual(self.choose(), "models:/xgboost_v1/2")

    def test_skips_invalid_and_incomparable_runs(self):
        self.add(0.99, 0.99, dataset="v2")
        self.add(0.99, 0.99, rows="99")
        self.add(float("nan"), 1)
        self.add(1, 1.1)
        self.add(1, None)
        self.add(1, 1)
        self.runs["7"].info.status = "FAILED"
        self.add(1, 1)
        self.page[-1].status = "PENDING_REGISTRATION"
        self.add(1, 1)
        self.runs["9"].info.lifecycle_stage = "deleted"
        self.assertEqual(self.choose(), "models:/xgboost_v1/1")

    def test_multiple_pages_and_order_independent_ranking(self):
        self.add(0.7, 0.9)
        self.add(0.8, 0.5)
        self.add(0.8, 0.6)
        self.add(0.8, 0.6)
        page = Page(self.page[::-1][:2])
        page.token = "next"
        self.client.search_model_versions.side_effect = [page, Page(self.page[:3])]
        self.assertEqual(self.choose(), "models:/xgboost_v1/4")
        self.assertEqual(self.client.search_model_versions.call_args.kwargs["page_token"], "next")

    def test_invalid_reference_cannot_move_an_alias(self):
        with self.assertRaises(ValueError):
            select(self.client, "models:/xgboost_v1@staging")
        with self.assertRaises(ValueError):
            confirm(self.client, "models:/xgboost_v1@champion")
        self.runs["1"].data.metrics.clear()
        with self.assertRaises(ValueError):
            self.choose()
        self.client.set_registered_model_alias.assert_not_called()
