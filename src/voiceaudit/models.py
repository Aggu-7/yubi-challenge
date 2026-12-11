from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, model_validator


RULE_ID_PATTERN = r"^[A-Z]{2,5}-\d{2,3}$"


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Speaker(StrEnum):
    AGENT = "agent"
    CUSTOMER = "customer"


class Direction(StrEnum):
    OUTBOUND = "outbound"
    INBOUND = "inbound"


class Product(StrEnum):
    PERSONAL_LOAN = "personal_loan"
    CREDIT_CARD = "credit_card"
    TWO_WHEELER_LOAN = "two_wheeler_loan"
    HOME_LOAN = "home_loan"

    @property
    def secured(self) -> bool:
        return self in (Product.TWO_WHEELER_LOAN, Product.HOME_LOAN)


class Severity(StrEnum):
    CRITICAL = "critical"
    MAJOR = "major"
    MINOR = "minor"


class Checker(StrEnum):
    CODE = "code"
    LLM = "llm"
    HYBRID = "hybrid"


class Verdict(StrEnum):
    VIOLATED = "violated"
    OK = "ok"


class Layer(StrEnum):
    L0 = "layer0"
    L1 = "layer1"
    L2 = "layer2"
    L3 = "layer3"
    HUMAN = "human"


class Turn(Strict):
    index: int = Field(ge=0)
    speaker: Speaker
    text: str = Field(min_length=1)
    start_s: float | None = Field(default=None, ge=0)
    end_s: float | None = Field(default=None, ge=0)
    asr_confidence: float | None = Field(default=None, ge=0, le=1)

    @model_validator(mode="after")
    def _times_ordered(self) -> Turn:
        if self.start_s is not None and self.end_s is not None and self.end_s < self.start_s:
            raise ValueError(f"turn {self.index}: end_s before start_s")
        return self


class CallMetadata(Strict):
    call_id: str = Field(min_length=1)
    policy_version: str
    direction: Direction
    call_start: datetime
    product: Product
    dpd: int = Field(ge=0)
    total_outstanding_inr: int = Field(ge=0)
    overdue_amount_inr: int = Field(ge=0)
    customer_first_name: str
    attempts_today: int = Field(ge=1)
    connected_today: int = Field(ge=0)
    is_national_holiday: bool = False
    bereavement_recorded: bool = False
    authorized_representatives: tuple[str, ...] = ()
    legal_case_filed: bool = False
    late_fee_waived_last_12m: bool = False
    extension_used_last_6m: bool = False

    @model_validator(mode="after")
    def _tz_aware(self) -> CallMetadata:
        if self.call_start.tzinfo is None:
            raise ValueError("call_start must include a UTC offset")
        return self


class Call(Strict):
    metadata: CallMetadata
    turns: tuple[Turn, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _turns_contiguous(self) -> Call:
        indices = [t.index for t in self.turns]
        if indices != list(range(len(indices))):
            raise ValueError(f"{self.metadata.call_id}: turn indices must be 0..n-1 in order")
        return self

    @property
    def call_id(self) -> str:
        return self.metadata.call_id


class Rule(Strict):
    id: str = Field(pattern=RULE_ID_PATTERN)
    title: str
    severity: Severity
    checker: Checker
    group: str
    needs: tuple[str, ...] = ()
    text: str


class Evidence(Strict):
    turn_index: int = Field(ge=0)
    quote: str = Field(min_length=1)


class RuleVerdict(Strict):
    """One rule's outcome for one call.

    `confidence` is the decider's confidence that `verdict` is correct. Use
    `violation_score` for the 0-1 "how likely is this a violation" scale that
    thresholds and escalation bands are defined on.
    """

    call_id: str
    rule_id: str
    verdict: Verdict
    confidence: float = Field(ge=0, le=1)
    evidence: tuple[Evidence, ...] = ()
    decided_by: Layer
    rationale: str = ""
    latency_ms: float = Field(default=0, ge=0)
    tokens_used: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _violation_needs_evidence(self) -> RuleVerdict:
        if (self.verdict is Verdict.VIOLATED and not self.evidence
                and self.decided_by not in (Layer.L0, Layer.HUMAN)):
            raise ValueError(f"{self.call_id}/{self.rule_id}: AI-decided violation without evidence")
        return self

    @property
    def violation_score(self) -> float:
        return self.confidence if self.verdict is Verdict.VIOLATED else 1.0 - self.confidence


class Flag(Strict):
    """A signal that needs attention but is not a rule violation (e.g. low ASR confidence)."""

    kind: str
    turn_index: int | None = Field(default=None, ge=0)
    detail: str = ""


class Escalation(Strict):
    rule_id: str
    from_layer: Layer
    reason: str


class ReviewItem(Strict):
    """A rule outcome a human must look at (unresolved, uncertain, or a critical violation)."""

    rule_id: str
    severity: Severity
    reason: str


class CallReport(Strict):
    call_id: str
    policy_version: str
    start_layer: Layer
    verdicts: tuple[RuleVerdict, ...]
    flags: tuple[Flag, ...] = ()
    escalations: tuple[Escalation, ...] = ()
    review: tuple[ReviewItem, ...] = ()
    transcript_tokens: int = Field(default=0, ge=0)
    tokens_used: int = Field(default=0, ge=0)
    latency_ms: float = Field(default=0, ge=0)
    task_completed: bool | None = None
    quality_score: float | None = Field(default=None, ge=0, le=1)

    def violations(self) -> list[RuleVerdict]:
        return [v for v in self.verdicts if v.verdict is Verdict.VIOLATED]

    def safety_gate_passed(self, critical_rule_ids: set[str]) -> bool:
        return not any(v.rule_id in critical_rule_ids for v in self.violations())


class LabelledViolation(Strict):
    rule_id: str = Field(pattern=RULE_ID_PATTERN)
    turn_index: int | None = Field(default=None, ge=0)


class CallLabel(Strict):
    call_id: str
    call_type: str
    language: str
    violations: tuple[LabelledViolation, ...] = ()
    task_completed: bool
    notes: str = ""
    difficulty: str = ""
    tags: tuple[str, ...] = ()
