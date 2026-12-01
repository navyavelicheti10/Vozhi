"""Pure deterministic eligibility; rule examples are test fixtures, not real scheme claims."""
import pytest
from pydantic import ValidationError
from govassist.beneficiary import (BeneficiaryProfile, evaluate_condition,
                                  evaluate_scheme, extract_profile, next_profile_question)
from govassist.api import db


SOURCE = "https://example.gov.in/test-policy"


def rule(field, operator, value=None, **kwargs):
    return {"field": field, "operator": operator, "value": value,
            "evidence": "Fixture requirement for engine testing only.", "source": SOURCE, **kwargs}


def scheme(*conditions):
    return {"id": "fixture", "scheme_name": "Test fixture", "official_link": SOURCE,
            "eligibility_rules_reviewed": True, "eligibility_rules": list(conditions)}


@pytest.mark.parametrize("age,status", [(17, "FAIL"), (18, "PASS"), (19, "PASS")])
def test_minimum_age_inclusive_boundary(age, status):
    assert evaluate_condition(rule("age", "gte", 18), {"age": age})["status"] == status


@pytest.mark.parametrize("age,status", [(59, "PASS"), (60, "PASS"), (61, "FAIL")])
def test_maximum_age_inclusive_boundary(age, status):
    assert evaluate_condition(rule("age", "lte", 60), {"age": age})["status"] == status


@pytest.mark.parametrize("income,status", [(199999, "PASS"), (200000, "PASS"), (200001, "FAIL")])
def test_income_boundary(income, status):
    assert evaluate_condition(rule("annual_income", "lte", 200000), {"annual_income": income})["status"] == status


def test_unknown_values_and_unsupported_fields_do_not_pass():
    assert evaluate_condition(rule("age", "gte", 18), {})["status"] == "UNKNOWN"
    assert evaluate_condition(rule("residency_certificate", "eq", True), {})["status"] == "UNKNOWN"
    assert evaluate_condition(rule("age", "unknown"), {"age": 30})["status"] == "UNKNOWN"
    assert evaluate_condition(rule("age", "not_applicable"), {})["status"] == "NOT_APPLICABLE"


def test_state_and_occupation_mismatch():
    candidate = scheme(rule("state", "eq", "Tamil Nadu"), rule("occupation", "in", ["farmer", "fisher"]))
    result = evaluate_scheme(candidate, {"state": "Karnataka", "occupation": "teacher"})
    assert result["status"] == "LIKELY_INELIGIBLE"
    assert len(result["failed_conditions"]) == 2
    assert all(item["evidence"] and item["source"] for item in result["failed_conditions"])


def test_multiple_criteria_and_targeted_question():
    candidate = scheme(rule("state", "eq", "Tamil Nadu"), rule("age", "gte", 18), rule("annual_income", "lte", 200000))
    result = evaluate_scheme(candidate, {"state": " tamil nadu ", "age": 30})
    assert result["status"] == "NEEDS_MORE_INFORMATION"
    assert len(result["passed_conditions"]) == 2
    assert result["additional_information_needed"] == ["annual_income"]
    assert next_profile_question(result) == "What is your annual income in rupees?"
    assert evaluate_scheme(candidate, {"state": "Tamil Nadu", "age": 30, "annual_income": 200000})["status"] == "LIKELY_ELIGIBLE"


def test_failure_dominates_unknown_without_relabeling_unknown():
    result = evaluate_scheme(scheme(rule("age", "gte", 18), rule("state", "eq", "Tamil Nadu")), {"age": 17})
    assert result["status"] == "LIKELY_INELIGIBLE"
    assert len(result["unknown_conditions"]) == 1
    assert result["unknown_conditions"][0]["status"] == "UNKNOWN"


def test_prose_or_unreviewed_rules_never_become_eligibility_claims():
    assert evaluate_scheme({"scheme_name": "Anything", "eligibility": "Adults may apply"}, {"age": 30})["status"] == "UNVERIFIED"
    unreviewed = scheme(rule("age", "gte", 18))
    unreviewed["eligibility_rules_reviewed"] = False
    assert evaluate_scheme(unreviewed, {"age": 30})["status"] == "UNVERIFIED"
    unreviewed["eligibility_rules_reviewed"] = "true"
    assert evaluate_scheme(unreviewed, {"age": 30})["status"] == "UNVERIFIED"


def test_invalid_or_unsourced_rules_require_review():
    missing_evidence = rule("age", "gte", 18, evidence="")
    assert evaluate_scheme(scheme(missing_evidence), {"age": 30})["status"] == "UNVERIFIED"
    assert evaluate_scheme(scheme(rule("age", "gte", "18")), {"age": 30})["status"] == "UNVERIFIED"
    assert evaluate_scheme(scheme(rule("age", "nonsense", 18)), {"age": 30})["status"] == "UNVERIFIED"
    assert evaluate_scheme(scheme(rule("age", "gte", 18, source="javascript:evil")), {"age": 30})["status"] == "UNVERIFIED"


def test_only_not_applicable_rules_do_not_imply_eligibility():
    assert evaluate_scheme(scheme(rule("age", "not_applicable")), {})["status"] == "UNVERIFIED"


@pytest.mark.parametrize("data", [{"age": -1}, {"age": 121}, {"age": True}, {"age": "30"},
                                   {"annual_income": -1}, {"annual_income": float("nan")},
                                   {"annual_income": True}, {"land_ownership": "true"},
                                   {"land_ownership": False, "landholding_acres": 2}, {"id_number": "private"}])
def test_profile_rejects_invalid_or_unnecessary_data(data):
    with pytest.raises(ValidationError):
        BeneficiaryProfile.model_validate(data)


def test_explicit_self_reports_and_corrections():
    profile = extract_profile("I am a farmer. I am 35 years old. I live in Tamil Nadu. My annual income is Rs 2 lakh. I own 1.5 acres.")
    assert profile.age == 35
    assert profile.occupation == "farmer"
    assert profile.state == "Tamil Nadu"
    assert profile.annual_income == 200000
    assert profile.landholding_acres == 1.5
    corrected = extract_profile("Actually, I am 36 years old. I moved to Karnataka. I don't own any land.", profile)
    assert corrected.age == 36
    assert corrected.state == "Karnataka"
    assert corrected.land_ownership is False
    assert corrected.landholding_acres == 0


@pytest.mark.parametrize("text", ["Maybe I am 40 years old", "My father is 60 years old", "If I am 40 years old, can I apply?",
                                  "Show schemes for age 40", "I am 40 or 50 years old", "My friend is a farmer"])
def test_ambiguous_or_third_party_text_cannot_overwrite_confirmed_facts(text):
    profile = extract_profile(text, {"age": 30, "occupation": "teacher"})
    assert profile.age == 30
    assert profile.occupation == "teacher"


def test_conflicting_self_reports_remain_unknown_or_preserve_previous():
    assert extract_profile("I am 30 years old. I am 40 years old.").age is None
    assert extract_profile("I am 30 years old. I am 40 years old.", {"age": 22}).age == 22


def test_voluntary_profile_storage_and_reset(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "profiles.db")
    db.init_db()
    db.claim_session("chat", "owner")
    assert db.get_profile("chat") == {}
    assert not db.profile_enabled("chat")
    db.save_profile("chat", {})
    assert db.profile_enabled("chat")
    assert db.get_profile("chat") == {}
    db.save_profile("chat", {"age": 30, "occupation": "farmer"})
    assert db.get_profile("chat") == {"age": 30, "occupation": "farmer"}
    db.clear_profile("chat")
    assert not db.profile_enabled("chat")
    assert db.get_profile("chat") == {}
    db.save_profile("chat", {"state": "Tamil Nadu"})
    db.delete_session("chat")
    assert db.get_profile("chat") == {}


def test_stable_scheme_identity_is_preferred():
    result = evaluate_scheme({"id": 12, "scheme_id": "source-stable-id"}, {})
    assert result["scheme_id"] == "source-stable-id"


@pytest.mark.parametrize("condition", [rule("age", "eq", "30"), rule("state", "eq", 3),
                                       rule("land_ownership", "eq", "true"), rule("age", "in", [18, "30"])])
def test_rule_type_mismatches_never_declare_ineligibility(condition):
    result = evaluate_scheme(scheme(condition), {"age": 30, "state": "Tamil Nadu", "land_ownership": True})
    assert result["status"] == "UNVERIFIED"


@pytest.mark.parametrize("text", ['My daughter says "I am 14 years old"',
                                  "The document says I am a farmer",
                                  'Can you explain "I am 40 years old"',
                                  "Example: I am 70 years old"] )
def test_quoted_or_reported_identity_is_not_a_confirmed_profile(text):
    result = extract_profile(text, {"age": 30, "occupation": "teacher"})
    assert result.age == 30
    assert result.occupation == "teacher"


def test_extreme_integer_input_is_invalid_rather_than_crashing():
    with pytest.raises(ValidationError):
        BeneficiaryProfile(annual_income=10**1000)
    assert evaluate_scheme(scheme(rule("annual_income", "lte", 10**1000)), {})["status"] == "UNVERIFIED"
