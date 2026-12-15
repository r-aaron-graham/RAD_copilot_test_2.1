"""Check scoring provenance with synthetic strings and no model calls."""

import unittest

from radcopilot.benchmark.scorer import score_cases


class CoverageTests(unittest.TestCase):
    def setUp(self):
        self.case = {"case_id": "a", "impression": "Sample A", "prediction": "Sample A"}

    def test_embedded_prediction_remains_supported(self):
        report = score_cases([self.case])
        self.assertEqual(report["count"], 1)
        self.assertEqual(report["coverage"], 1)
        self.assertEqual(report["items"][0]["predicted_text"], "Sample A")

    def test_missing_new_result_never_reuses_old_prediction(self):
        for outputs in ({}, [], [""], ["  "], {"a": {}}, {"a": {"prediction": ""}}):
            with self.subTest(outputs=outputs):
                report = score_cases([self.case], predictions=outputs)
                self.assertEqual(report["items"], [])
                self.assertEqual(report["unscored"], 1)
                self.assertEqual(report["errors"][0]["case_id"], "a")
                self.assertEqual(report["pass_rate_all"], 0)

    def test_failed_callback_is_unscored_without_raw_exception(self):
        def unavailable(case):
            raise RuntimeError("private fixture detail")

        report = score_cases([self.case], predictor=unavailable)
        self.assertEqual(report["count"], 0)
        self.assertEqual(report["coverage"], 0)
        self.assertEqual(report["unscored"], 1)
        self.assertNotIn("private fixture detail", str(report))

    def test_partial_batch_exposes_both_denominators(self):
        cases = [self.case, {**self.case, "case_id": "b"}]
        report = score_cases(cases, predictions={"a": "Sample A"}, pass_threshold=0.5)
        self.assertEqual(report["attempted"], 2)
        self.assertEqual(report["count"], 1)
        self.assertEqual(report["unscored"], 1)
        self.assertEqual(report["coverage"], 0.5)
        self.assertEqual(report["aggregate"]["pass_rate"], 1)
        self.assertEqual(report["pass_rate_all"], 0.5)

    def test_malformed_row_and_limit(self):
        report = score_cases([None, self.case, self.case], max_cases=2)
        self.assertEqual(report["errors"][0]["case_index"], 0)
        self.assertEqual(report["coverage"], 0.5)
        self.assertTrue(report["truncated"])

    def test_empty_batch_has_no_denominator(self):
        report = score_cases([])
        self.assertIsNone(report["coverage"])
        self.assertIsNone(report["pass_rate_all"])

    def test_ambiguous_input_rejected(self):
        report = score_cases([self.case], predictions=["old"], predictor=lambda case: "new")
        self.assertFalse(report["ok"])

    def test_new_outputs_take_precedence(self):
        for source in ({"predictions": {"a": "New output"}},
                       {"predictions": ["New output"]},
                       {"predictor": lambda case: {"prediction": "New output"}}):
            with self.subTest(source=source):
                report = score_cases([self.case], **source)
                self.assertEqual(report["items"][0]["predicted_text"], "New output")
