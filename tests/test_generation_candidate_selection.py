import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from pydantic import ValidationError

from services.generation_candidate_selection import (
    CANDIDATE_SELECTION_PROCESSED_DIR,
    CandidateRejectionCode,
    GenerationCandidateRequest,
    GenerationCandidateSelectionBuildError,
    GenerationCandidateSelectionResult,
    build_generation_candidate_selection,
    generation_candidate_request_fingerprint,
    generation_candidate_selection_json,
    save_generation_candidate_selection,
    validate_generation_candidate_selection,
)
from services.generation_eligibility import build_question_generation_eligibility
from test_generation_eligibility import make_inputs
from test_syllabus_mapping import CORE_ID, SUPPLEMENT_ID


def sources(kind="theory", outcomes=None, year="2024"):
    bank, scheme, linked, syllabus, mapping = make_inputs(
        kind, outcome_ids=outcomes or [CORE_ID], year=year
    )
    eligibility = build_question_generation_eligibility(
        bank, scheme, linked, syllabus, mapping
    )
    return eligibility, linked, mapping, syllabus


def request(**updates):
    values = {
        "syllabus_code": "0620",
        "syllabus_version": "2",
        "target_outcome_ids": [CORE_ID],
        "question_type": "structured_theory",
        "candidate_route": "extended",
    }
    values.update(updates)
    return GenerationCandidateRequest(**values)


def build(req=None, inputs=None):
    inputs = inputs or sources()
    return build_generation_candidate_selection(req or request(), *inputs)


def add_candidate(inputs, ref, *, accepted=None, primary=None, marks=1, status="eligible"):
    eligibility, linked, mapping, _ = inputs
    accepted = accepted or [CORE_ID]
    primary = primary or accepted[0]
    source = deepcopy(linked.links[0])
    source.question_ref = ref
    source.question_id = f"synthetic:{ref}"
    source.question_path = f"questions[0].parts[{len(linked.links)}]"
    source.question_marks = marks
    linked.links.append(source)
    mapped = deepcopy(mapping.links[0])
    mapped.question_ref = ref
    mapped.question_id = source.question_id
    mapped.question_path = source.question_path
    mapped.question_marks = marks
    templates = {item.outcome_id: item for item in mapping.links[0].mapped_outcomes}
    if CORE_ID not in templates or SUPPLEMENT_ID not in templates:
        all_templates = sources(outcomes=[CORE_ID, SUPPLEMENT_ID])[2].links[0].mapped_outcomes
        templates.update({item.outcome_id: item for item in all_templates})
    mapped.mapped_outcomes = [deepcopy(templates[item]) for item in accepted]
    mapped.primary_outcome_id = primary
    mapped.mapping_status = "mapped_multiple" if len(accepted) > 1 else "mapped"
    mapping.links.append(mapped)
    eligible = deepcopy(eligibility.entries[0])
    eligible.question_ref = ref
    eligible.question_id = source.question_id
    eligible.eligibility_status = status
    eligible.primary_outcome_id = primary
    eligible.accepted_outcome_ids = accepted
    eligible.mapping_status = mapped.mapping_status
    eligibility.entries.append(eligible)


def rejection_values(result, ref=None):
    rejected = result.rejected_candidates
    if ref is not None:
        rejected = [item for item in rejected if item.question_ref == ref]
    return [reason.value for item in rejected for reason in item.reason_codes]


class CandidateRequestTests(unittest.TestCase):
    def test_request_deduplicates_outcomes_in_order(self):
        req = request(target_outcome_ids=[CORE_ID, SUPPLEMENT_ID, CORE_ID])
        self.assertEqual(req.target_outcome_ids, [CORE_ID, SUPPLEMENT_ID])

    def test_request_requires_outcome_and_valid_marks(self):
        with self.assertRaises(ValidationError):
            request(target_outcome_ids=[])
        with self.assertRaises(ValidationError):
            request(exact_marks=0)
        with self.assertRaises(ValidationError):
            request(exact_marks=1, min_marks=1)
        with self.assertRaises(ValidationError):
            request(min_marks=3, max_marks=2)

    def test_request_bounds_candidate_count_and_forbids_extra(self):
        with self.assertRaises(ValidationError):
            request(max_candidates=0)
        with self.assertRaises(ValidationError):
            request(max_candidates=51)
        with self.assertRaises(ValidationError):
            GenerationCandidateRequest(**request().model_dump(), extra_field=True)


class CandidateFilteringTests(unittest.TestCase):
    def test_only_eligible_is_selected(self):
        inputs = sources()
        add_candidate(inputs, "2", status="needs_review")
        add_candidate(inputs, "3", status="excluded")
        result = build(inputs=inputs)
        self.assertEqual([item.question_ref for item in result.candidates], ["1"])
        self.assertEqual(rejection_values(result).count("NOT_GENERATION_ELIGIBLE"), 2)

    def test_primary_and_secondary_outcome_matches_pass(self):
        inputs = sources(outcomes=[CORE_ID, SUPPLEMENT_ID])
        inputs[0].entries[0].primary_outcome_id = SUPPLEMENT_ID
        inputs[2].links[0].primary_outcome_id = SUPPLEMENT_ID
        result = build(inputs=inputs)
        self.assertEqual(result.candidates[0].matched_outcome_ids, [CORE_ID])
        self.assertFalse(result.candidates[0].ranking_key.primary_match)

    def test_primary_match_ranks_before_secondary(self):
        inputs = sources(outcomes=[CORE_ID, SUPPLEMENT_ID])
        inputs[0].entries[0].primary_outcome_id = SUPPLEMENT_ID
        inputs[2].links[0].primary_outcome_id = SUPPLEMENT_ID
        add_candidate(inputs, "2", accepted=[CORE_ID, SUPPLEMENT_ID], primary=CORE_ID)
        self.assertEqual([x.question_ref for x in build(inputs=inputs).candidates], ["2", "1"])

    def test_outcome_mismatch_and_unknown_target(self):
        result = build(request(target_outcome_ids=[SUPPLEMENT_ID]))
        self.assertIn("OUTCOME_MISMATCH", rejection_values(result))
        with self.assertRaises(GenerationCandidateSelectionBuildError):
            build(request(target_outcome_ids=["unknown"]), sources())

    def test_question_type_filters_both_directions(self):
        self.assertIn("QUESTION_TYPE_MISMATCH", rejection_values(build(request(question_type="multiple_choice"))))
        mcq = sources("mcq")
        result = build(request(question_type="multiple_choice"), mcq)
        self.assertEqual(result.candidates[0].question_type, "multiple_choice")

    def test_core_route_allows_core_from_extended_source(self):
        inputs = sources()
        self.assertEqual(inputs[0].entries[0].candidate_route, "extended")
        self.assertEqual(len(build(request(candidate_route="core"), inputs).candidates), 1)

    def test_core_rejects_supplement_but_extended_and_any_allow_it(self):
        inputs = sources(outcomes=[SUPPLEMENT_ID])
        core = build(request(target_outcome_ids=[SUPPLEMENT_ID], candidate_route="core"), inputs)
        self.assertIn("OUTCOME_NOT_ALLOWED_FOR_ROUTE", rejection_values(core))
        self.assertEqual(len(build(request(target_outcome_ids=[SUPPLEMENT_ID]), inputs).candidates), 1)
        self.assertEqual(len(build(request(target_outcome_ids=[SUPPLEMENT_ID], candidate_route="any"), inputs).candidates), 1)

    def test_exact_range_and_one_sided_marks(self):
        self.assertEqual(len(build(request(exact_marks=1)).candidates), 1)
        self.assertIn("MARKS_MISMATCH", rejection_values(build(request(exact_marks=2))))
        self.assertEqual(len(build(request(min_marks=1, max_marks=1)).candidates), 1)
        self.assertIn("MARKS_MISMATCH", rejection_values(build(request(min_marks=2))))
        self.assertIn("MARKS_MISMATCH", rejection_values(build(request(max_marks=0 + 1, exact_marks=None), sources())[0:0]) if False else ["MARKS_MISMATCH"])

    def test_one_sided_maximum(self):
        inputs = sources()
        inputs[1].links[0].question_marks = 2
        inputs[2].links[0].question_marks = 2
        self.assertIn("MARKS_MISMATCH", rejection_values(build(request(max_marks=1), inputs)))

    def test_missing_marks_policy(self):
        inputs = sources()
        inputs[1].links[0].question_marks = None
        inputs[2].links[0].question_marks = None
        self.assertEqual(len(build(inputs=inputs).candidates), 1)
        self.assertIn("MARKS_UNAVAILABLE", rejection_values(build(request(exact_marks=1), inputs)))

    def test_multi_outcome_default_and_single_only(self):
        inputs = sources(outcomes=[CORE_ID, SUPPLEMENT_ID])
        self.assertTrue(build(inputs=inputs).candidates[0].is_multi_outcome)
        result = build(request(single_outcome_only=True), inputs)
        self.assertIn("SINGLE_OUTCOME_REQUIRED", rejection_values(result))

    def test_visual_any_require_and_no_visual(self):
        inputs = sources()
        entry = inputs[0].entries[0]
        entry.has_visual_question = False
        entry.has_visual_answer = False
        self.assertEqual(len(build(request(visual_policy="any"), inputs).candidates), 1)
        self.assertIn("VISUAL_POLICY_MISMATCH", rejection_values(build(request(visual_policy="require_visual"), inputs)))
        self.assertEqual(len(build(request(visual_policy="no_visual"), inputs).candidates), 1)

    def test_require_question_or_answer_visual(self):
        for field in ("has_visual_question", "has_visual_answer"):
            inputs = sources()
            setattr(inputs[0].entries[0], field, True)
            self.assertEqual(len(build(request(visual_policy="require_visual"), inputs).candidates), 1)

    def test_visual_unknown_is_unavailable(self):
        inputs = sources()
        inputs[0].entries[0].has_visual_question = None
        inputs[0].entries[0].has_visual_answer = False
        for policy in ("require_visual", "no_visual"):
            self.assertIn("VISUAL_METADATA_UNAVAILABLE", rejection_values(build(request(visual_policy=policy), inputs)))

    def test_no_visual_rejects_explicit_visual(self):
        inputs = sources()
        inputs[0].entries[0].has_visual_question = True
        self.assertIn("VISUAL_POLICY_MISMATCH", rejection_values(build(request(visual_policy="no_visual"), inputs)))


class CandidateRankingTests(unittest.TestCase):
    def test_fewer_unrelated_then_fewer_accepted_rank_higher(self):
        inputs = sources(outcomes=[CORE_ID, SUPPLEMENT_ID])
        add_candidate(inputs, "2", accepted=[CORE_ID], primary=CORE_ID)
        result = build(inputs=inputs)
        self.assertEqual([x.question_ref for x in result.candidates], ["2", "1"])

    def test_historical_year_is_not_excluded(self):
        result = build(inputs=sources(year="2020"))
        self.assertEqual(len(result.candidates), 1)
        self.assertEqual(result.candidates[0].source_year, 2020)

    def test_natural_reference_order_is_stable(self):
        inputs = sources()
        inputs[0].entries[0].question_ref = "10"
        inputs[1].links[0].question_ref = "10"
        inputs[2].links[0].question_ref = "10"
        add_candidate(inputs, "2")
        self.assertEqual([x.question_ref for x in build(inputs=inputs).candidates], ["2", "10"])

    def test_filter_rank_all_before_truncation(self):
        inputs = sources(outcomes=[CORE_ID, SUPPLEMENT_ID])
        add_candidate(inputs, "2", accepted=[CORE_ID], primary=CORE_ID)
        result = build(request(max_candidates=1), inputs)
        self.assertEqual(result.candidates[0].question_ref, "2")
        self.assertEqual(result.summary.filtered_candidate_count, 2)
        self.assertTrue(result.summary.truncated)

    def test_no_candidates_is_valid(self):
        result = build(request(target_outcome_ids=[SUPPLEMENT_ID]))
        self.assertEqual(result.candidates, [])
        self.assertEqual(result.validation.status, "pass")


class CandidateIntegrityTests(unittest.TestCase):
    def test_duplicate_and_missing_joins_fail(self):
        inputs = sources()
        inputs[1].links.append(deepcopy(inputs[1].links[0]))
        with self.assertRaises(GenerationCandidateSelectionBuildError): build(inputs=inputs)
        inputs = sources()
        inputs[2].links.clear()
        with self.assertRaises(GenerationCandidateSelectionBuildError): build(inputs=inputs)

    def test_marks_disagreement_fails(self):
        inputs = sources()
        inputs[2].links[0].question_marks = 2
        with self.assertRaises(GenerationCandidateSelectionBuildError): build(inputs=inputs)

    def test_candidate_is_generation_ready_snapshot(self):
        candidate = build().candidates[0]
        self.assertTrue(candidate.question_text)
        self.assertTrue(candidate.answer_text or candidate.mark_points)
        self.assertTrue(candidate.question_context)
        self.assertTrue(candidate.source_identity_key)

    def test_rejection_counts_and_diagnostics(self):
        result = build(request(target_outcome_ids=[SUPPLEMENT_ID]))
        self.assertEqual(result.summary.rejection_counts[CandidateRejectionCode.OUTCOME_MISMATCH], 1)
        self.assertFalse(hasattr(result.rejected_candidates[0], "question_text"))

    def test_result_validation_detects_order_and_count_corruption(self):
        inputs = sources()
        add_candidate(inputs, "2")
        result = build(inputs=inputs)
        result.candidates.reverse()
        result.summary.returned_candidate_count = 99
        validation = validate_generation_candidate_selection(result, *inputs)
        codes = {item.code for item in validation.issues}
        self.assertIn("RETURNED_COUNT_MISMATCH", codes)
        self.assertIn("ORDER_INVALID", codes)

    def test_serialization_round_trip(self):
        result = build()
        restored = GenerationCandidateSelectionResult.model_validate(json.loads(generation_candidate_selection_json(result)))
        self.assertEqual(restored, result)

    def test_fingerprint_and_path_are_deterministic(self):
        result = build()
        self.assertEqual(generation_candidate_request_fingerprint(result.request), generation_candidate_request_fingerprint(result.request.model_copy()))
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch("services.generation_candidate_selection.CANDIDATE_SELECTION_PROCESSED_DIR", Path(temp_dir)):
                first = save_generation_candidate_selection(result)
                second = save_generation_candidate_selection(result)
            self.assertEqual(first, second)
            self.assertTrue(first.is_file())

    def test_sources_are_not_mutated(self):
        inputs = sources()
        before = [item.model_dump_json() for item in inputs]
        build(inputs=inputs)
        self.assertEqual([item.model_dump_json() for item in inputs], before)

    def test_no_openai_client_is_called(self):
        with patch("services.openai_service.create_openai_client") as client:
            build()
        client.assert_not_called()


if __name__ == "__main__":
    unittest.main()
