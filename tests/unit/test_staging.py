"""A política de staging é exercitada sem acesso à VM1."""

import unittest
from types import SimpleNamespace as Obj
from unittest.mock import Mock

from flight_delay.staging import confirm, rank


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

    def search(self, page_token=None):
        return Page(v for page in self.pages.values() for v in page)

    def add(self, f1, recall, precision=0.8, name="xgboost_v1"):
        page = self.pages.setdefault(name, Page())
        number = str(len(page) + 1)
        run_id = number if name == "xgboost_v1" else name + "-" + number
        page.append(Obj(name=name, version=number, run_id=run_id, status="READY"))
        self.runs[run_id] = Obj(
            info=Obj(status="FINISHED", lifecycle_stage="active"),
            data=Obj(metrics={"f1_macro": f1, "recall_severe_delay": recall, "precision_ontime": precision}),
        )

    def choose(self):
        return rank(self.client, "models:/xgboost_v1/1")[0]

    def test_first_deploy_and_confirmation_are_separate(self):
        self.add(0.61, 0.4)
        uri = self.choose()
        self.assertEqual(uri, "models:/xgboost_v1/2")
        self.client.search_model_versions.assert_called_once_with(page_token=None)
        self.client.set_registered_model_alias.assert_not_called()
        confirm(self.client, uri)
        self.client.set_registered_model_alias.assert_called_once_with("xgboost_v1", "staging", "2")

    def test_tie_favors_live_but_keeps_equal_and_lower_fallbacks(self):
        self.add(0.60, 0.40)
        self.add(0.55, 0.38, name="xgboost_v7")
        order = rank(self.client, "", "models:/xgboost_v1/2")
        self.assertEqual(order, ["models:/xgboost_v1/2", "models:/xgboost_v1/1", "models:/xgboost_v7/1"])

    def test_initial_and_alias_only_break_ties(self):
        self.add(0.60, 0.40)
        self.assertEqual(rank(self.client, "models:/xgboost_v1/2")[0], "models:/xgboost_v1/2")
        self.aliases["staging"] = "2"
        self.assertEqual(self.choose(), "models:/xgboost_v1/2")
        self.add(0.75, 0.45)
        self.assertEqual(self.choose(), "models:/xgboost_v1/3")

    def test_scores_can_compensate_for_lower_recall(self):
        self.add(0.75, 0.37, 0.84, name="xgboost_v7")
        self.assertEqual(self.choose(), "models:/xgboost_v7/1")

    def test_on_time_precision_can_outweigh_better_f1(self):
        self.add(0.61, 0.40, 0.70)
        self.add(0.60, 0.40, 0.85)
        self.assertEqual(self.choose(), "models:/xgboost_v1/3")

    def test_precision_has_double_the_weight_of_f1_or_recall(self):
        # A média simples escolheria a V7 (0,69 vs. 0,68).
        # Com 50% na precisão, a V8 ganha (0,72 vs. 0,6975).
        self.add(0.75, 0.60, 0.72, name="xgboost_v7")
        self.add(0.68, 0.52, 0.84, name="xgboost_v8")
        self.assertEqual(self.choose(), "models:/xgboost_v8/1")

    def test_precision_is_not_the_only_criterion(self):
        self.add(0.30, 0.20, 0.95)
        self.assertEqual(self.choose(), "models:/xgboost_v1/1")

    def test_full_precision_without_rounding(self):
        self.add(0.60, 0.40, 0.80001)
        self.assertEqual(self.choose(), "models:/xgboost_v1/2")

    def test_dataset_rows_and_library_versions_are_not_filters(self):
        self.add(0.71, 0.60, 0.88, name="xgboost_v7")
        self.runs["1"].data.params = dict(dataset_version="v1", test_rows="100", sklearn="1.5.2")
        self.runs["xgboost_v7-1"].data.params = dict(dataset_version="v7", test_rows="91", sklearn="1.9.1")
        self.assertEqual(self.choose(), "models:/xgboost_v7/1")
        self.client.download_artifacts.assert_not_called()

    def test_recall_alone_can_improve(self):
        self.add(0.60, 0.45)
        self.assertEqual(self.choose(), "models:/xgboost_v1/2")

    def test_skips_invalid_runs_and_missing_metrics(self):
        self.add(float("nan"), 1)
        self.add(1, 1.1)
        self.add(1, None)
        self.add(1, 1, -0.1)
        self.add(1, 1)
        del self.runs["6"].data.metrics["precision_ontime"]
        self.add(1, 1)
        self.runs["7"].info.status = "FAILED"
        self.add(1, 1)
        self.page[-1].status = "PENDING_REGISTRATION"
        self.add(1, 1)
        self.runs["9"].info.lifecycle_stage = "deleted"
        self.assertEqual(rank(self.client, ""), ["models:/xgboost_v1/1"])

    def test_unscored_reference_does_not_block_others(self):
        self.runs["1"].data.metrics.clear()
        self.add(0.5, 0.3, name="new_model")
        self.assertEqual(rank(self.client, "", "models:/xgboost_v1/1"), ["models:/new_model/1"])

    def test_missing_run_is_skipped_but_connection_errors_propagate(self):
        self.add(0.7, 0.5)
        missing = RuntimeError("run removed")
        missing.error_code = "RESOURCE_DOES_NOT_EXIST"
        self.client.get_run.side_effect = [missing, self.runs["2"]]
        self.assertEqual(self.choose(), "models:/xgboost_v1/2")
        self.client.get_run.side_effect = ConnectionError()
        with self.assertRaises(ConnectionError):
            self.choose()

    def test_multiple_pages_and_order_independent_ranking(self):
        self.add(0.7, 0.6)
        self.add(0.8, 0.5)
        self.add(0.8, 0.6)
        self.add(0.8, 0.6)
        page = Page(self.page[::-1][:2])
        page.token = "next"
        self.client.search_model_versions.side_effect = [page, Page(self.page[:3])]
        self.assertEqual(self.choose(), "models:/xgboost_v1/4")
        self.assertEqual(self.client.search_model_versions.call_args_list[1].kwargs["page_token"], "next")

    def test_no_eligible_versions_or_invalid_uri_cannot_move_an_alias(self):
        with self.assertRaises(ValueError):
            confirm(self.client, "models:/xgboost_v1@champion")
        self.runs["1"].data.metrics.clear()
        with self.assertRaises(ValueError):
            self.choose()
        self.client.set_registered_model_alias.assert_not_called()

    def test_all_seven_families_compete_with_independent_version_numbers(self):
        self.add(0.63, 0.41)
        self.aliases["staging"] = "2"
        for i in range(1, 7):
            name = f"xgboost_v{i + 1}"
            self.add(0.65 + i / 100, 0.50, name=name)
        order = rank(self.client, "models:/xgboost_v1/1")
        self.assertEqual(order[0], "models:/xgboost_v7/1")
        self.assertEqual(order[1], "models:/xgboost_v6/1")
        self.assertEqual(order[-2:], ["models:/xgboost_v1/2", "models:/xgboost_v1/1"])
        self.assertEqual(len(order), 8)

    def test_new_names_and_later_pages_are_discovered_without_configuration(self):
        self.add(0.7, 0.6, name="xgboost_v8")
        self.add(0.8, 0.7, name="xgboost_v100")
        self.add(0.9, 0.8, name="random_forest")
        first = Page(self.page + self.pages["xgboost_v8"])
        first.token = "next"
        second = Page(self.pages["random_forest"] + self.pages["xgboost_v100"])
        self.client.search_model_versions.side_effect = [first, second]
        order = rank(self.client, "models:/xgboost_v1/1")
        self.assertEqual(order, ["models:/random_forest/1", "models:/xgboost_v100/1",
                                 "models:/xgboost_v8/1", "models:/xgboost_v1/1"])

    def test_new_family_can_receive_staging_and_become_the_reference(self):
        self.aliases["staging"] = "1"
        self.add(0.8, 0.7, name="Forest 2.0-beta")
        uri = self.choose()
        self.assertEqual(uri, "models:/Forest 2.0-beta/1")
        confirm(self.client, uri)
        self.client.set_registered_model_alias.assert_called_once_with("Forest 2.0-beta", "staging", "1")
        self.client.delete_registered_model_alias.assert_called_once_with("xgboost_v1", "staging")
        self.aliases.pop("staging")
        self.all_aliases["Forest 2.0-beta"] = {"staging": "1"}
        self.assertEqual(rank(self.client, "", uri)[0], uri)

    def test_unusable_names_and_missing_metrics_do_not_block_other_candidates(self):
        for name in ("bad/name", "bad@alias", "bad\nMODEL_URI=other", "bad?query"):
            self.add(1, 1, name=name)
        self.add(1, 1, name="unrelated")
        self.runs["unrelated-1"].data.metrics.clear()
        self.add(0.7, 0.5, name="xgboost_v8")
        self.assertEqual(self.choose(), "models:/xgboost_v8/1")

    def test_confirmation_rejects_an_unknown_version_or_conflicting_aliases(self):
        with self.assertRaises(ValueError):
            confirm(self.client, "models:/missing/1")
        self.add(0.8, 0.7, name="xgboost_v8")
        self.aliases["staging"] = "1"
        self.all_aliases["xgboost_v8"] = {"staging": "1"}
        with self.assertRaises(ValueError):
            confirm(self.client, "models:/xgboost_v8/1")
        self.client.set_registered_model_alias.assert_not_called()
        self.client.delete_registered_model_alias.assert_not_called()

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
        self.assertEqual(rank(self.client, "models:/xgboost_v1/1", live)[0], live)
        with self.assertRaises(ValueError):
            rank(self.client, live, "models:/xgboost_v1/1")
        self.aliases["staging"] = "1"
        with self.assertRaises(ValueError):
            self.choose()
