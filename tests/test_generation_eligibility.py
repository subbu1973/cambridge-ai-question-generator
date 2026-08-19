import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from services.generation_eligibility import (
    ELIGIBILITY_PROCESSED_DIR,
    GENERATION_ELIGIBILITY_POLICY_VERSION,
    GenerationEligibilityReasonCode,
    QuestionGenerationEligibilityArtifact,
    _summary,
    build_question_generation_eligibility,
    question_generation_eligibility_json,
    save_question_generation_eligibility,
    validate_generation_eligibility,
)
from services.openai_service import (
    MultipleChoiceOptions,
    link_question_bank_and_mark_scheme,
    validate_question_bank,
)
from services.syllabus_mapping import build_question_syllabus_mapping
from test_guardrails import make_bank, make_mark_scheme
from test_syllabus_mapping import (
    CORE_ID,
    SUPPLEMENT_ID,
    mapping_syllabus,
    nested_context_bank,
    semantic,
)


def make_inputs(
    kind="theory",
    *,
    year="2024",
    outcome_ids=None,
):
    component = {"mcq": "2", "theory": "4", "practical": "6", "unknown": "4"}[kind]
    bank = make_bank(year, component)
    scheme = make_mark_scheme(year, component)
    if kind == "mcq":
        bank.paper.paper_type = "multiple_choice"
        bank.questions[0].question_type = "multiple_choice"
        bank.questions[0].options = MultipleChoiceOptions(
            A="One", B="Two", C="Three", D="Four"
        )
        scheme.paper.paper_type = "multiple_choice"
        scheme.entries[0].correct_option = "B"
        scheme.entries[0].answer_text = "B"
    elif kind == "theory":
        bank.paper.paper_type = "structured_theory"
        scheme.paper.paper_type = "structured_theory"
    elif kind == "practical":
        bank.paper.paper_type = "practical_planning"
        scheme.paper.paper_type = "practical_planning"
    else:
        bank.paper.paper_type = "unclassified"
        scheme.paper.paper_type = "other"

    result = link_question_bank_and_mark_scheme(bank, scheme)
    assert result.linked_question_bank is not None
    linked = result.linked_question_bank
    syllabus = mapping_syllabus()
    selected = outcome_ids or [CORE_ID]
    mapping = build_question_syllabus_mapping(
        linked, syllabus, [semantic(selected, primary=selected[0])]
    )
    return bank, scheme, linked, syllabus, mapping


def make_leaf_inputs():
    bank = nested_context_bank(
        "A reaction is investigated.",
        "Use the information provided.",
        "State the observation.",
    )
    bank.validation = validate_question_bank(bank)
    scheme = make_mark_scheme("2020", "4")
    scheme.entries[0].question_ref = "7(a)(i)"
    scheme.entries[0].answer_text = "A visible observation."
    scheme.paper.paper_type = "structured_theory"
    result = link_question_bank_and_mark_scheme(bank, scheme)
    assert result.linked_question_bank is not None
    linked = result.linked_question_bank
    syllabus = mapping_syllabus()
    mapping = build_question_syllabus_mapping(
        linked, syllabus, [semantic([CORE_ID])]
    )
    return bank, scheme, linked, syllabus, mapping


def build(inputs):
    return build_question_generation_eligibility(*inputs)


def reason_values(entry):
    return [reason.value for reason in entry.reason_codes]


class GenerationEligibilityTests(unittest.TestCase):
    def test_fully_eligible_mcq(self):
        artifact = build(make_inputs("mcq"))
        self.assertEqual(artifact.entries[0].eligibility_status, "eligible")
        self.assertEqual(artifact.entries[0].paper_type, "multiple_choice")

    def test_fully_eligible_structured_theory_leaf(self):
        artifact = build(make_leaf_inputs())
        self.assertEqual(artifact.entries[0].question_ref, "7(a)(i)")
        self.assertEqual(artifact.entries[0].eligibility_status, "eligible")

    def test_historical_year_remains_eligible(self):
        artifact = build(make_inputs("theory", year="2020"))
        self.assertEqual(artifact.year_compatibility, "historical_out_of_range")
        self.assertEqual(artifact.entries[0].eligibility_status, "eligible")

    def test_known_practical_component_is_excluded(self):
        artifact = build(make_inputs("practical"))
        entry = artifact.entries[0]
        self.assertEqual(entry.eligibility_status, "excluded")
        self.assertIn("UNSUPPORTED_MVP_COMPONENT", reason_values(entry))

    def test_unknown_paper_type_needs_review(self):
        artifact = build(make_inputs("unknown"))
        self.assertEqual(artifact.entries[0].eligibility_status, "needs_review")
        self.assertIn("UNKNOWN_PAPER_TYPE", reason_values(artifact.entries[0]))

    def test_question_bank_validation_fail_excludes(self):
        inputs = make_inputs()
        inputs[0].validation.status = "fail"
        artifact = build(inputs)
        self.assertIn("QUESTION_BANK_VALIDATION_FAILED", reason_values(artifact.entries[0]))
        self.assertEqual(artifact.entries[0].eligibility_status, "excluded")

    def test_mark_scheme_validation_fail_excludes(self):
        inputs = make_inputs()
        inputs[1].validation.status = "fail"
        artifact = build(inputs)
        self.assertIn("MARK_SCHEME_VALIDATION_FAILED", reason_values(artifact.entries[0]))

    def test_syllabus_validation_fail_excludes(self):
        inputs = make_inputs()
        inputs[3].validation.status = "fail"
        artifact = build(inputs)
        self.assertIn("SYLLABUS_VALIDATION_FAILED", reason_values(artifact.entries[0]))

    def test_mapping_validation_fail_excludes(self):
        inputs = make_inputs()
        inputs[4].validation.status = "fail"
        artifact = build(inputs)
        self.assertIn("MAPPING_VALIDATION_FAILED", reason_values(artifact.entries[0]))

    def test_missing_validation_summaries_need_review(self):
        inputs = make_inputs()
        inputs[0].validation = None
        inputs[1].validation = None
        inputs[3].validation = None
        inputs[4].validation = None
        entry = build(inputs).entries[0]
        self.assertEqual(entry.eligibility_status, "needs_review")
        self.assertEqual(
            reason_values(entry)[:4],
            [
                "QUESTION_BANK_VALIDATION_MISSING",
                "MARK_SCHEME_VALIDATION_MISSING",
                "SYLLABUS_VALIDATION_MISSING",
                "MAPPING_VALIDATION_MISSING",
            ],
        )

    def test_no_accepted_mapping_is_excluded(self):
        inputs = make_inputs()
        link = inputs[4].links[0]
        link.mapping_status = "unmapped"
        link.mapped_outcomes = []
        link.primary_outcome_id = None
        entry = build(inputs).entries[0]
        self.assertEqual(entry.eligibility_status, "excluded")
        self.assertIn("NO_ACCEPTED_MAPPING", reason_values(entry))

    def test_mapping_needs_review(self):
        inputs = make_inputs()
        inputs[4].links[0].mapping_status = "needs_review"
        entry = build(inputs).entries[0]
        self.assertEqual(entry.eligibility_status, "needs_review")
        self.assertIn("MAPPING_REQUIRES_REVIEW", reason_values(entry))

    def test_mapping_uncertain(self):
        inputs = make_inputs()
        inputs[4].links[0].mapping_status = "uncertain"
        entry = build(inputs).entries[0]
        self.assertEqual(entry.eligibility_status, "needs_review")

    def test_current_syllabus_not_compatible(self):
        inputs = make_inputs()
        inputs[4].links[0].current_syllabus_compatibility = "not_compatible"
        entry = build(inputs).entries[0]
        self.assertEqual(entry.eligibility_status, "excluded")
        self.assertIn("CURRENT_SYLLABUS_NOT_COMPATIBLE", reason_values(entry))

    def test_current_syllabus_uncertain(self):
        inputs = make_inputs()
        inputs[4].links[0].current_syllabus_compatibility = "uncertain"
        entry = build(inputs).entries[0]
        self.assertEqual(entry.eligibility_status, "needs_review")
        self.assertIn(
            "CURRENT_SYLLABUS_COMPATIBILITY_UNCERTAIN", reason_values(entry)
        )

    def test_current_syllabus_partially_compatible(self):
        inputs = make_inputs()
        inputs[4].links[0].current_syllabus_compatibility = "partially_compatible"
        entry = build(inputs).entries[0]
        self.assertEqual(entry.eligibility_status, "needs_review")
        self.assertIn("CURRENT_SYLLABUS_PARTIALLY_COMPATIBLE", reason_values(entry))

    def test_question_extraction_needs_review(self):
        inputs = make_inputs()
        inputs[2].links[0].question_extraction_status = "needs_review"
        entry = build(inputs).entries[0]
        self.assertIn("SOURCE_EXTRACTION_REQUIRES_REVIEW", reason_values(entry))
        self.assertEqual(entry.eligibility_status, "needs_review")

    def test_mark_scheme_partial_needs_review(self):
        inputs = make_inputs()
        inputs[2].links[0].mark_scheme_extraction_status = "partial"
        entry = build(inputs).entries[0]
        self.assertIn("SOURCE_EXTRACTION_REQUIRES_REVIEW", reason_values(entry))

    def test_link_needs_review(self):
        inputs = make_inputs()
        inputs[2].links[0].link_status = "needs_review"
        entry = build(inputs).entries[0]
        self.assertIn("LINK_REQUIRES_REVIEW", reason_values(entry))
        self.assertEqual(entry.eligibility_status, "needs_review")

    def test_mcq_missing_keyed_answer(self):
        inputs = make_inputs("mcq")
        inputs[2].links[0].correct_option = None
        entry = build(inputs).entries[0]
        self.assertIn("ANSWER_EVIDENCE_INSUFFICIENT", reason_values(entry))
        self.assertEqual(entry.eligibility_status, "needs_review")

    def test_structured_without_answer_evidence(self):
        inputs = make_inputs()
        inputs[2].links[0].answer_text = " "
        inputs[2].links[0].mark_points = []
        entry = build(inputs).entries[0]
        self.assertIn("ANSWER_EVIDENCE_INSUFFICIENT", reason_values(entry))

    def test_visual_item_with_evidence_is_eligible(self):
        inputs = make_inputs()
        inputs[2].links[0].has_visual_question = True
        inputs[2].links[0].has_visual_answer = True
        entry = build(inputs).entries[0]
        self.assertEqual(entry.eligibility_status, "eligible")
        self.assertTrue(entry.has_visual_question)
        self.assertTrue(entry.has_visual_answer)

    def test_core_route_is_preserved(self):
        inputs = make_inputs("mcq")
        inputs[0].paper.paper_number = "1"
        inputs[1].paper.paper_number = "1"
        inputs[2].paper_number = "1"
        inputs[4].component_number = "1"
        inputs[4].candidate_route = "core"
        entry = build(inputs).entries[0]
        self.assertEqual(entry.candidate_route, "core")
        self.assertEqual(entry.eligibility_status, "eligible")

    def test_extended_supplement_route_is_preserved(self):
        artifact = build(make_inputs("mcq", outcome_ids=[SUPPLEMENT_ID]))
        entry = artifact.entries[0]
        self.assertEqual(entry.candidate_route, "extended")
        self.assertEqual(entry.eligibility_status, "eligible")
        self.assertEqual(entry.accepted_outcome_ids, [SUPPLEMENT_ID])

    def test_mapped_multiple_can_be_eligible(self):
        artifact = build(make_inputs(outcome_ids=[CORE_ID, SUPPLEMENT_ID]))
        entry = artifact.entries[0]
        self.assertEqual(entry.mapping_status, "mapped_multiple")
        self.assertEqual(entry.eligibility_status, "eligible")

    def test_exclusion_precedes_review(self):
        inputs = make_inputs("practical")
        inputs[0].validation = None
        entry = build(inputs).entries[0]
        self.assertEqual(entry.eligibility_status, "excluded")
        self.assertIn("QUESTION_BANK_VALIDATION_MISSING", reason_values(entry))
        self.assertIn("UNSUPPORTED_MVP_COMPONENT", reason_values(entry))

    def test_reason_order_is_deterministic(self):
        inputs = make_inputs("unknown")
        inputs[0].validation = None
        inputs[2].links[0].question_extraction_status = "partial"
        first = reason_values(build(inputs).entries[0])
        second = reason_values(build(inputs).entries[0])
        self.assertEqual(first, second)
        order = [reason.value for reason in GenerationEligibilityReasonCode]
        self.assertEqual(first, sorted(first, key=order.index))

    def test_reason_codes_are_not_duplicated(self):
        inputs = make_inputs()
        inputs[4].links[0].mapping_status = "needs_review"
        inputs[4].links[0].review_reasons = ["Review semantics."]
        reasons = reason_values(build(inputs).entries[0])
        self.assertEqual(len(reasons), len(set(reasons)))

    def test_summary_counts_are_derived(self):
        artifact = build(make_inputs())
        self.assertEqual(artifact.summary.total_question_refs, 1)
        self.assertEqual(artifact.summary.eligible_refs, 1)
        self.assertEqual(artifact.summary.needs_review_refs, 0)
        self.assertEqual(artifact.summary.excluded_refs, 0)

    def test_duplicate_eligibility_refs_are_detected(self):
        inputs = make_inputs()
        artifact = build(inputs)
        artifact.entries.append(deepcopy(artifact.entries[0]))
        artifact.summary = _summary(artifact.entries)
        validation = validate_generation_eligibility(
            artifact, inputs[2], inputs[4]
        )
        self.assertIn("DUPLICATE_QUESTION_REF", {i.code for i in validation.issues})

    def test_invalid_primary_outcome_is_detected(self):
        inputs = make_inputs()
        artifact = build(inputs)
        artifact.entries[0].primary_outcome_id = "not-accepted"
        validation = validate_generation_eligibility(
            artifact, inputs[2], inputs[4]
        )
        self.assertIn(
            "PRIMARY_OUTCOME_NOT_ACCEPTED", {i.code for i in validation.issues}
        )

    def test_serialization_round_trip(self):
        artifact = build(make_inputs())
        restored = QuestionGenerationEligibilityArtifact.model_validate(
            json.loads(question_generation_eligibility_json(artifact))
        )
        self.assertEqual(restored, artifact)
        self.assertEqual(restored.policy_version, GENERATION_ELIGIBILITY_POLICY_VERSION)

    def test_no_openai_client_is_invoked(self):
        with (
            patch("services.openai_service.create_openai_client") as openai_client,
            patch("services.syllabus_mapping.create_openai_client") as mapping_client,
        ):
            build(make_inputs())
        openai_client.assert_not_called()
        mapping_client.assert_not_called()

    def test_upstream_artifacts_are_not_mutated(self):
        inputs = make_inputs()
        before = [item.model_dump_json() for item in inputs]
        build(inputs)
        self.assertEqual([item.model_dump_json() for item in inputs], before)

    def test_save_uses_separate_deterministic_path(self):
        artifact = build(make_inputs())
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch(
                "services.generation_eligibility.ELIGIBILITY_PROCESSED_DIR",
                Path(temp_dir),
            ):
                saved = save_question_generation_eligibility(artifact)
            self.assertEqual(
                saved.name, "0620_s24_41_generation_eligibility.json"
            )
            self.assertTrue(saved.is_file())


if __name__ == "__main__":
    unittest.main()