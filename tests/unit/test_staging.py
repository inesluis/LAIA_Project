"""A política de staging é exercitada sem acesso à VM1."""

import unittest
from types import SimpleNamespace as Obj
from unittest.mock import Mock, patch

from flight_delay.staging import NAMES, confirm, rank


class Page(list):
    token = None


class StagingTests(unittest.TestCase):
    def setUp(self):
        self.client = Mock()
        self.aliases = {"champion": "1"}
        self.all_aliases = {"xgboost_v1": self.aliases}
        self.client.get_registered_model.side_effect = lambda name: Obj(aliases=self.all_aliases.get(name, {}))
        self.runs = {}
        self.page = Page()
        self.client.get_run.side_effect = self.runs.__getitem__
        self.pages = {"xgboost_v1": self.page}
        self.client.search_model_versions.side_effect = self.search
        self.add(0.60, 0.40)

    def search(self, query, page_token=None):
        return self.pages.get(query.split("'")[1], Page())

    def add(self, f1, recall, dataset="v1", rows="100", name="xgboost_v1"):
        page = self.pages.setdefault(name, Page())
        number = str(len(page) + 1)
        run_id = number if name == "xgboost_v1" else name + "-" + number
        page.append(Obj(version=number, run_id=run_id, status="READY"))
        self.runs[run_id] = Obj(
            info=Obj(status="FINISHED", lifecycle_stage="active"),
            data=Obj(metrics={"f1_macro": f1, "recall_severe_delay": recall},
                     params={"dataset_version": dataset, "test_rows": rows}),
        )

    def choose(self):
        return rank(self.client, "models:/xgboost_v1/1")[0]

    def test_first_deploy_and_confirmation_are_separate(self):
        self.add(0.61, 0.4)
        uri = self.choose()
        self.assertEqual(uri, "models:/xgboost_v1/2")
        self.assertEqual(self.client.search_model_versions.call_count, 7)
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
        self.assertEqual(rank(self.client, "models:/xgboost_v1@staging")[0], "models:/xgboost_v1/2")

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
        self.client.search_model_versions.side_effect = [page, Page(self.page[:3])] + [Page()] * 6
        self.assertEqual(self.choose(), "models:/xgboost_v1/4")
        self.assertEqual(self.client.search_model_versions.call_args_list[1].kwargs["page_token"], "next")

    def test_invalid_reference_cannot_move_an_alias(self):
        with self.assertRaises(ValueError):
            rank(self.client, "models:/xgboost_v1@staging")[0]
        with self.assertRaises(ValueError):
            confirm(self.client, "models:/xgboost_v1@champion")
        self.runs["1"].data.metrics.clear()
        with self.assertRaises(ValueError):
            self.choose()
        self.client.set_registered_model_alias.assert_not_called()

    def test_all_seven_families_compete_with_independent_version_numbers(self):
        self.add(0.63, 0.41)
        self.aliases["staging"] = "2"
        for i, name in enumerate(NAMES[1:], 1):
            self.add(0.65 + i / 100, 0.50, name=name)
        order = rank(self.client, "models:/xgboost_v1/1")
        self.assertEqual(order[0], "models:/xgboost_v7/1")
        self.assertEqual(order[1], "models:/xgboost_v6/1")
        self.assertEqual(order[-1], "models:/xgboost_v1/2")
        self.assertEqual(len(order), 7)

    def test_confirmation_moves_only_staging(self):
        self.aliases["staging"] = "1"
        self.add(0.8, 0.7, name="xgboost_v7")
        uri = self.choose()
        confirm(self.client, uri)
        self.client.set_registered_model_alias.assert_called_once_with("xgboost_v7", "staging", "1")
        self.client.delete_registered_model_alias.assert_called_once_with("xgboost_v1", "staging")

    def test_repeated_check_uses_actual_deployment(self):
        self.add(0.8, 0.7, name="xgboost_v7")
        self.all_aliases["xgboost_v7"] = {"staging": "1"}
        self.assertEqual(self.choose(), "models:/xgboost_v7/1")
        live = "models:/xgboost_v7/1"
        self.assertEqual(rank(self.client, "models:/xgboost_v1/1", live), [live])
        with self.assertRaises(ValueError):
            rank(self.client, live, "models:/xgboost_v1/1")
        self.aliases["staging"] = "1"
        with self.assertRaises(ValueError):
            self.choose()

    @patch("flight_delay.staging.class_counts")
    def test_project_parquets_require_matching_support(self, counts):
        self.runs["1"].data.params["dataset_version"] = "dataset_completo.v1.parquet"
        self.add(0.80, 0.55, "dataset_completo.v2.parquet", name="xgboost_v7")
        counts.return_value = (70, 20, 10)
        self.assertEqual(self.choose(), "models:/xgboost_v7/1")
        counts.side_effect = [(70, 20, 10), (60, 30, 10)]
        self.assertEqual(self.choose(), "models:/xgboost_v1/1")
        counts.side_effect = OSError("sem artefactos")
        self.assertEqual(self.choose(), "models:/xgboost_v1/1")
