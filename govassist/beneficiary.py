"""Validated voluntary profiles and evidence-backed deterministic eligibility.

No rules are inferred from prose. A corpus maintainer must explicitly review and
attach machine-readable conditions before this module can evaluate a scheme.
"""
from enum import StrEnum
import math
import re
from typing import Any, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, StrictInt, ValidationError, field_validator, model_validator


def _finite_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


class BeneficiaryProfile(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    state: str | None = Field(default=None, max_length=100)
    district: str | None = Field(default=None, max_length=100)
    age: StrictInt | None = Field(default=None, ge=0, le=120)
    occupation: str | None = Field(default=None, max_length=120)
    education: str | None = Field(default=None, max_length=150)
    annual_income: float | None = Field(default=None, ge=0, le=1e12, strict=True)
    income_range: str | None = Field(default=None, max_length=150)
    gender: str | None = Field(default=None, max_length=80)
    land_ownership: bool | None = Field(default=None, strict=True)
    landholding_acres: float | None = Field(default=None, ge=0, le=1e8, strict=True)
    business_type: str | None = Field(default=None, max_length=150)
    employment_status: str | None = Field(default=None, max_length=120)
    family_context: str | None = Field(default=None, max_length=500)

    @model_validator(mode="after")
    def consistent_land(self):
        if self.land_ownership is False and self.landholding_acres is not None and self.landholding_acres > 0:
            raise ValueError("Land ownership conflicts with positive landholding")
        return self

    @field_validator("annual_income", "landholding_acres", mode="before")
    @classmethod
    def finite_number(cls, value):
        if value is not None and not _finite_number(value):
            raise ValueError("A finite number is required")
        return value

    @field_validator("state", "district", "occupation", "education", "income_range", "gender",
                     "business_type", "employment_status", "family_context")
    @classmethod
    def normalize_text(cls, value):
        if value is None:
            return value
        value = re.sub(r"\s+", " ", value).strip()
        if not value:
            raise ValueError("Use null for unknown information")
        return value


_STATES = (
    "Andaman and Nicobar Islands", "Andhra Pradesh", "Arunachal Pradesh", "Assam", "Bihar", "Chandigarh",
    "Chhattisgarh", "Dadra and Nagar Haveli and Daman and Diu", "Delhi", "Goa", "Gujarat", "Haryana",
    "Himachal Pradesh", "Jammu and Kashmir", "Jharkhand", "Karnataka", "Kerala", "Ladakh", "Lakshadweep",
    "Madhya Pradesh", "Maharashtra", "Manipur", "Meghalaya", "Mizoram", "Nagaland", "Odisha", "Puducherry",
    "Punjab", "Rajasthan", "Sikkim", "Tamil Nadu", "Telangana", "Tripura", "Uttar Pradesh", "Uttarakhand", "West Bengal",
)
_UNCERTAIN = re.compile(r"\b(maybe|perhaps|might|could|not sure|possibly|for example|if|suppose|assume|hypothetical|or)\b", re.I)
_OCCUPATIONS = "farmer|student|teacher|entrepreneur|fisherman|fisherwoman|fisher|weaver|artisan|worker|unemployed|retired|self-employed"
_REPORTED = re.compile(r"\b(document|certificate|example|quote|says|said|friend|father|mother|wife|husband|daughter|son|brother|sister)\b", re.I)


def extract_profile(query: str, existing: dict | BeneficiaryProfile | None = None) -> BeneficiaryProfile:
    """Extract conservative first-person English self-reports, never identity data.

    Missing/ambiguous facts retain existing values. Explicit new statements serve
    as corrections. Conflicting self-reports within one turn are left unchanged.
    Translation belongs at the workflow boundary; this parser does not guess a
    user's age, gender, income or residence from a document or scheme query.
    """
    profile = existing if isinstance(existing, BeneficiaryProfile) else BeneficiaryProfile.model_validate(existing or {})
    candidates: dict[str, set] = {}

    def offer(field, value):
        candidates.setdefault(field, set()).add(value)

    # Quoted text is evidence about someone else unless explicitly confirmed separately.
    unquoted = re.sub(r'"[^"\n]*"|“[^”\n]*”|`[^`\n]*`', "", query or "")
    for sentence in re.split(r"[!?\n]|\.(?:\s|$)", unquoted):
        if _UNCERTAIN.search(sentence) or _REPORTED.search(sentence):
            continue
        for age in re.findall(r"\b(?:I am|I'm|my age is|I am actually|I'm actually)\s+(\d{1,3})(?:\s+years?(?:\s+old)?|(?=\s*(?:$|[,;])))", sentence, re.I):
            if 0 <= int(age) <= 120:
                offer("age", int(age))
        for match in re.finditer(r"\b(?:I am|I'm)\s+(?:an?\s+)?("+_OCCUPATIONS+r")\b", sentence, re.I):
            offer("occupation", match.group(1).lower())
        for state in _STATES:
            if re.search(r"\b(?:I (?:live|reside)(?:\s+currently)? in|I am from|I'm from|my state is|I moved to)\s+"+re.escape(state)+r"\b", sentence, re.I):
                offer("state", state)
        for match in re.finditer(r"\bmy (?:annual|yearly) income is\s*(?:INR|Rs\.?|₹)?\s*([\d,]+(?:\.\d+)?)\s*(lakh|lakhs|crore|crores)?\b", sentence, re.I):
            value = float(match.group(1).replace(",", ""))
            multiplier = 1e7 if (match.group(2) or "").lower().startswith("crore") else 1e5 if match.group(2) else 1
            if value * multiplier <= 1e12:
                offer("annual_income", value * multiplier)
        for match in re.finditer(r"\bI own\s+([\d]+(?:\.\d+)?)\s+acres?\b", sentence, re.I):
            value = float(match.group(1))
            if value <= 1e8:
                offer("landholding_acres", value)
                offer("land_ownership", value > 0)
        if re.search(r"\bI (?:do not|don't) own (?:any )?land\b", sentence, re.I):
            offer("land_ownership", False)
            offer("landholding_acres", 0.0)
        for gender in re.findall(r"\b(?:I am|I'm)\s+(?:a\s+)?(male|female|non-binary|woman|man)\b", sentence, re.I):
            offer("gender", {"woman": "female", "man": "male"}.get(gender.lower(), gender.lower()))
    updates = {field: next(iter(values)) for field, values in candidates.items() if len(values) == 1}
    return BeneficiaryProfile.model_validate({**profile.model_dump(), **updates})


class ConditionStatus(StrEnum):
    PASS = "PASS"
    FAIL = "FAIL"
    UNKNOWN = "UNKNOWN"
    NOT_APPLICABLE = "NOT_APPLICABLE"


class EligibilityStatus(StrEnum):
    LIKELY_ELIGIBLE = "LIKELY_ELIGIBLE"
    LIKELY_INELIGIBLE = "LIKELY_INELIGIBLE"
    NEEDS_MORE_INFORMATION = "NEEDS_MORE_INFORMATION"
    UNVERIFIED = "UNVERIFIED"


class EligibilityCondition(BaseModel):
    model_config = ConfigDict(extra="forbid")
    field: str = Field(min_length=1, max_length=120)
    operator: Literal["eq", "in", "gte", "lte", "unknown", "not_applicable"]
    value: Any = None
    evidence: str = Field(min_length=1, max_length=4000)
    source: str = Field(min_length=1, max_length=2000)
    label: str | None = Field(default=None, max_length=200)

    @field_validator("evidence")
    @classmethod
    def nonempty_evidence(cls, value):
        if not value.strip():
            raise ValueError("Condition evidence is required")
        return value.strip()

    @field_validator("source")
    @classmethod
    def valid_source(cls, value):
        parsed = urlsplit(value)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password:
            raise ValueError("A source URL is required")
        return value

    @model_validator(mode="after")
    def valid_operand(self):
        if self.operator in {"eq", "in", "gte", "lte"} and self.value is None:
            raise ValueError("A comparison value is required")
        if self.operator == "in" and (not isinstance(self.value, list) or not self.value):
            raise ValueError("Membership conditions need a nonempty list")
        if self.operator in {"gte", "lte"} and not _finite_number(self.value):
            raise ValueError("Numeric bounds must be finite numbers")
        if self.operator in {"eq", "in", "gte", "lte"} and self.field in BeneficiaryProfile.model_fields:
            values = self.value if self.operator == "in" else [self.value]
            numeric = self.field in {"age", "annual_income", "landholding_acres"}
            if numeric and any(not _finite_number(value) for value in values):
                raise ValueError("Numeric profile fields require finite numeric rule values")
            if self.field == "land_ownership" and any(not isinstance(value, bool) for value in values):
                raise ValueError("Land ownership requires boolean rule values")
            if not numeric and self.field != "land_ownership":
                if self.operator in {"gte", "lte"} or any(not isinstance(value, str) for value in values):
                    raise ValueError("Text profile fields require text rule values")
        return self


def _same(left, right):
    if isinstance(left, str) and isinstance(right, str):
        return left.strip().casefold() == right.strip().casefold()
    if isinstance(left, bool) != isinstance(right, bool):
        return False
    return left == right


def evaluate_condition(condition: EligibilityCondition | dict, profile: BeneficiaryProfile | dict) -> dict:
    condition = condition if isinstance(condition, EligibilityCondition) else EligibilityCondition.model_validate(condition)
    profile = profile if isinstance(profile, BeneficiaryProfile) else BeneficiaryProfile.model_validate(profile)
    actual = profile.model_dump().get(condition.field)
    if condition.operator == "not_applicable":
        status = ConditionStatus.NOT_APPLICABLE
    elif condition.operator == "unknown" or condition.field not in BeneficiaryProfile.model_fields or actual is None:
        status = ConditionStatus.UNKNOWN
    elif condition.operator == "eq":
        status = ConditionStatus.PASS if _same(actual, condition.value) else ConditionStatus.FAIL
    elif condition.operator == "in":
        status = ConditionStatus.PASS if any(_same(actual, value) for value in condition.value) else ConditionStatus.FAIL
    elif isinstance(actual, bool) or not isinstance(actual, (int, float)):
        status = ConditionStatus.UNKNOWN
    else:
        passes = actual >= condition.value if condition.operator == "gte" else actual <= condition.value
        status = ConditionStatus.PASS if passes else ConditionStatus.FAIL
    return {"field": condition.field, "label": condition.label or condition.field.replace("_", " "),
            "operator": condition.operator, "required_value": condition.value, "status": status.value,
            "evidence": condition.evidence, "source": condition.source}


def evaluate_scheme(scheme: dict, profile: BeneficiaryProfile | dict) -> dict:
    """Evaluate reviewed AND conditions; unknowns never count as pass or fail."""
    profile = profile if isinstance(profile, BeneficiaryProfile) else BeneficiaryProfile.model_validate(profile)
    output = {"scheme_name": scheme.get("scheme_name", ""), "scheme_id": scheme.get("scheme_id", scheme.get("id")),
              "status": EligibilityStatus.UNVERIFIED.value, "conditions": [], "passed_conditions": [],
              "failed_conditions": [], "unknown_conditions": [], "additional_information_needed": [],
              "official_source": scheme.get("official_link") or scheme.get("source") or "",
              "notice": "Final eligibility is determined by the scheme's official authority."}
    rules = scheme.get("eligibility_rules")
    if scheme.get("eligibility_rules_reviewed") is not True or not isinstance(rules, list) or not rules:
        output["reason"] = "No reviewed structured eligibility rules are available for this scheme."
        return output
    try:
        conditions = [evaluate_condition(rule, profile) for rule in rules]
    except (ValidationError, ValueError, TypeError):
        output["reason"] = "Structured eligibility rules are invalid or lack source evidence and need review."
        return output
    output["conditions"] = conditions
    for condition in conditions:
        key = {ConditionStatus.PASS: "passed_conditions", ConditionStatus.FAIL: "failed_conditions",
               ConditionStatus.UNKNOWN: "unknown_conditions"}.get(condition["status"])
        if key:
            output[key].append(condition)
    output["additional_information_needed"] = list(dict.fromkeys(condition["field"] for condition in output["unknown_conditions"]))
    if output["failed_conditions"]:
        output["status"] = EligibilityStatus.LIKELY_INELIGIBLE.value
    elif output["unknown_conditions"]:
        output["status"] = EligibilityStatus.NEEDS_MORE_INFORMATION.value
    elif output["passed_conditions"]:
        output["status"] = EligibilityStatus.LIKELY_ELIGIBLE.value
    else:
        output["reason"] = "All conditions are marked not applicable; eligibility has not been established."
    return output


def next_profile_question(result: dict) -> str | None:
    """Ask one targeted question without requesting a complete personal form."""
    fields = result.get("additional_information_needed") or []
    if not fields:
        return None
    questions = {"age": "What is your age?", "state": "Which state do you live in?",
                 "occupation": "What is your occupation?", "annual_income": "What is your annual income in rupees?",
                 "education": "What is your highest completed education?", "land_ownership": "Do you own any land?",
                 "landholding_acres": "How many acres of land do you own?", "employment_status": "What is your employment status?"}
    field = fields[0]
    if field not in BeneficiaryProfile.model_fields:
        return "The scheme has a requirement that needs verification with its official authority."
    return questions.get(field, f"What is your {field.replace('_', ' ')}?")
