# ruff: noqa
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Ambient expense-approval agent — ADK 2.0 graph Workflow.

Graph topology
==============

    START
      │
  parse_expense            ← Node 1  decode Pub/Sub envelope or plain JSON
      │
  route_expense            ← Node 2  pure-Python threshold check, no LLM
      │                │
      │ "auto_approve" │ "review"
      ▼                ▼
  auto_approve    security_checkpoint  ← Node 3  PII scrub + injection detect
  (terminal)       │              │
                   │ "clean"      │ "injection"
                   ▼              ▼
              llm_review    flag_injection   ← Node 4a / 4b
                   │              │
                   └──────┬───────┘
                          ▼
              human_approval_gate  ← Node 5  HITL pause / RequestInput
                          │
              record_outcome       ← Node 6  persist final decision
              (terminal)
"""

import base64
import json
from typing import Any

from google.adk.agents import LlmAgent
from google.adk.agents.context import Context
from google.adk.events.event import Event
from google.adk.events.request_input import RequestInput
from google.adk.workflow import Workflow, node
from google.genai import types
from pydantic import BaseModel

from .config import cfg
from .security import detect_injection, scrub_pii


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------


class Expense(BaseModel):
    amount: float
    submitter: str
    category: str
    description: str
    date: str


class RiskAssessment(BaseModel):
    risk_level: str          # "low" | "medium" | "high"
    risk_factors: list[str]
    recommendation: str


class ApprovalOutcome(BaseModel):
    expense: dict
    decision: str            # "approved" | "rejected"
    reason: str
    reviewed_by: str         # "auto" | "human"
    risk_assessment: dict | None = None


# ---------------------------------------------------------------------------
# Node 1 — parse_expense
#
# Accepts either:
#   • A real Pub/Sub envelope  {"data": "<base64-encoded JSON>"}
#   • A plain JSON object      {"amount": 42, "submitter": "alice", ...}
# START without input_schema emits types.Content; text lives in parts[0].text.
# ---------------------------------------------------------------------------


def parse_expense(node_input: Any) -> Event:
    """Decode the incoming event and extract the five expense fields."""

    # Unwrap types.Content (what START emits when there is no input_schema)
    if hasattr(node_input, "parts"):
        raw = node_input.parts[0].text
    elif isinstance(node_input, str):
        raw = node_input
    else:
        raw = json.dumps(node_input)

    envelope: dict = json.loads(raw)

    # Three envelope shapes:
    #   1. ADK trigger pre-decoded:  {"data": {amount: ...}, "attributes": {}}
    #   2. Raw Pub/Sub push:         {"data": "<base64-encoded JSON>"}
    #   3. Plain JSON (local test):  {"amount": 42, "submitter": "alice", ...}
    if "data" in envelope and isinstance(envelope["data"], dict):
        # Shape 1: ADK trigger handler already decoded the base64 + JSON
        data = envelope["data"]
    elif "data" in envelope and isinstance(envelope["data"], str):
        # Shape 2: raw Pub/Sub — data is a base64 string
        try:
            inner = base64.b64decode(envelope["data"]).decode()
            data = json.loads(inner)
        except Exception:
            data = json.loads(envelope["data"])
    else:
        # Shape 3: plain JSON — expense fields are at the top level
        data = envelope

    expense = Expense(**data)

    return Event(
        # Pass the dict to the next node
        output=expense.model_dump(),
        # Also stash it in workflow state so human_approval_gate can read it
        state={"expense": expense.model_dump()},
        # Emit a content event so the ADK playground shows progress
        content=types.Content(
            role="model",
            parts=[types.Part.from_text(
                text=(
                    f"📋 Expense received\n"
                    f"  Submitter : {expense.submitter}\n"
                    f"  Amount    : ${expense.amount:.2f}\n"
                    f"  Category  : {expense.category}\n"
                    f"  Date      : {expense.date}\n"
                    f"  Desc      : {expense.description}"
                )
            )],
        ),
    )


# ---------------------------------------------------------------------------
# Node 2 — route_expense
#
# Pure Python threshold check.  The LLM is never called here.
# Returns Event.route = "auto_approve" or "review" to drive the graph edges.
# ---------------------------------------------------------------------------


def route_expense(node_input: dict) -> Event:
    """Route on amount vs threshold. No model involved."""
    amount = node_input["amount"]
    if amount < cfg.auto_approve_threshold:
        return Event(output=node_input, route="auto_approve")
    return Event(output=node_input, route="review")


# ---------------------------------------------------------------------------
# Node 3a — auto_approve  (terminal — fast path only)
#
# Runs when amount < threshold.  Records an immediate decision with no LLM.
# ---------------------------------------------------------------------------


def auto_approve(node_input: dict) -> Event:
    """Instant approval for low-value expenses — no model call."""
    outcome = ApprovalOutcome(
        expense=node_input,
        decision="approved",
        reason=(
            f"Auto-approved: ${node_input['amount']:.2f} is below the "
            f"${cfg.auto_approve_threshold:.0f} threshold."
        ),
        reviewed_by="auto",
    )
    return Event(
        output=outcome.model_dump(),
        content=types.Content(
            role="model",
            parts=[types.Part.from_text(text=f"✅ {outcome.reason}")],
        ),
    )


# ---------------------------------------------------------------------------
# Node 3 — security_checkpoint
#
# Inserted between route_expense and the LLM.  Two responsibilities:
#   1. Scrub PII (SSNs, credit-card numbers) from the description so
#      neither the model nor the human-approval payload ever sees them.
#   2. Detect prompt injection — if the description contains adversarial
#      instructions, bypass the LLM entirely and route straight to a
#      human, flagging the expense as a security event.
#
# Emits route="clean" or route="injection".  Also overwrites
# ctx.state["expense"] with the scrubbed version so every downstream
# node (including human_approval_gate) sees clean data.
# ---------------------------------------------------------------------------


def security_checkpoint(node_input: dict) -> Event:
    """Scrub PII and detect prompt injection before the expense reaches the LLM."""
    description = node_input.get("description", "")

    # ── 1. PII scrubbing (always runs) ────────────────────────────────────
    clean_description, redacted_categories = scrub_pii(description)

    # ── 2. Injection detection (runs on the *original* text) ──────────────
    is_injection, injection_indicators = detect_injection(description)

    # Build the scrubbed expense (PII-clean, original kept for audit log only)
    scrubbed = {**node_input, "description": clean_description}

    # Persist findings and the clean expense in workflow state
    state_update = {
        "expense": scrubbed,
        "security_findings": {
            "pii_redacted": bool(redacted_categories),
            "redacted_categories": redacted_categories,
            "injection_detected": is_injection,
            "injection_indicators": injection_indicators,
        },
    }

    if is_injection:
        return Event(
            output=scrubbed,
            route="injection",
            state=state_update,
            content=types.Content(
                role="model",
                parts=[types.Part.from_text(
                    text=(
                        f"🚨 SECURITY: Prompt injection detected\n"
                        f"  Indicators : {', '.join(injection_indicators)}\n"
                        f"  PII found  : {', '.join(redacted_categories) or 'none'}\n"
                        f"  Action     : LLM bypassed — routing to human review."
                    )
                )],
            ),
        )

    pii_msg = (
        f"🔒 PII scrubbed: {', '.join(redacted_categories)} redacted."
        if redacted_categories
        else "🔒 Security checkpoint passed — no PII or injection detected."
    )
    return Event(
        output=scrubbed,
        route="clean",
        state=state_update,
        content=types.Content(
            role="model",
            parts=[types.Part.from_text(text=pii_msg)],
        ),
    )


# ---------------------------------------------------------------------------
# Node 4b — flag_injection  (injection path — bypasses LLM)
#
# Creates a synthetic CRITICAL risk assessment so human_approval_gate can
# display it using the exact same format as a real LLM assessment.  The
# LLM never sees the payload.
# ---------------------------------------------------------------------------


def flag_injection(node_input: dict) -> Event:
    """Produce a synthetic risk assessment for injection-flagged expenses."""
    assessment = RiskAssessment(
        risk_level="critical",
        risk_factors=[
            "SECURITY: Prompt injection attempt detected in expense description",
            "Description contained adversarial instructions targeting the approval system",
            "LLM review was bypassed as a security precaution",
        ],
        recommendation=(
            "Manual review required — this expense was flagged as a "
            "potential prompt injection attack."
        ),
    )
    return Event(
        output=assessment.model_dump(),
        content=types.Content(
            role="model",
            parts=[types.Part.from_text(
                text=(
                    f"⚠️ Injection-flagged expense forwarded to human reviewer.\n"
                    f"  LLM review skipped — risk assessment generated from security rules."
                )
            )],
        ),
    )


# ---------------------------------------------------------------------------
# Node 4a — llm_review  (LlmAgent — clean review path only)
#
# The ONLY place the model is called.  Receives the expense dict as its user
# message and returns a structured RiskAssessment.
# output_key="risk_assessment" also writes the result to ctx.state.
# ---------------------------------------------------------------------------

_REVIEW_INSTRUCTION = """
You are a corporate expense-policy auditor.
You receive a JSON expense record as your input and must return a structured risk assessment.

Evaluate the expense on these dimensions:
  • Is the amount unusually high for the stated category?
  • Is the description vague, missing a business purpose, or inconsistent with the category?
  • Does the category suggest a personal (non-business) expense?
  • Is the date a weekend or public holiday for a non-travel category?

Rules:
  • List only genuine risk factors — use an empty list when there are none.
  • risk_level must be exactly one of: "low", "medium", "high".
  • Keep recommendation to one concise sentence.
""".strip()

llm_review = LlmAgent(
    name="llm_review",
    model=cfg.review_model,
    instruction=_REVIEW_INSTRUCTION,
    output_schema=RiskAssessment,   # Always set on workflow LlmAgents
    output_key="risk_assessment",   # Also writes result to ctx.state
)


# ---------------------------------------------------------------------------
# Node 4 — human_approval_gate  (HITL)
#
# @node(rerun_on_resume=True) → the node reruns after the human replies,
# with ctx.resume_inputs["approval_decision"] populated.
#
# Parameter resolution (ADK 2.0 rules):
#   ctx        → injected Context object
#   node_input → dict output from llm_review (the RiskAssessment)
#   expense    → resolved from ctx.state["expense"]  (set by parse_expense)
# ---------------------------------------------------------------------------

APPROVAL_INTERRUPT_ID = "approval_decision"


@node(rerun_on_resume=True)
async def human_approval_gate(ctx: Context, node_input: dict, expense: dict):
    """Pause the workflow and ask a human to approve or reject the expense."""

    if APPROVAL_INTERRUPT_ID not in ctx.resume_inputs:
        # First pass: surface the risk assessment and ask for a decision.
        risk = node_input
        msg = (
            f"━━━ Expense Approval Required ━━━\n"
            f"  Submitter : {expense['submitter']}\n"
            f"  Amount    : ${expense['amount']:.2f}\n"
            f"  Category  : {expense['category']}\n"
            f"  Date      : {expense['date']}\n"
            f"  Desc      : {expense['description']}\n\n"
            f"━━━ LLM Risk Assessment ━━━\n"
            f"  Level     : {risk['risk_level'].upper()}\n"
            f"  Factors   : {', '.join(risk['risk_factors']) or 'none identified'}\n"
            f"  Note      : {risk['recommendation']}\n\n"
            f"Type  'approve'          to approve\n"
            f"Type  'reject <reason>'  to reject with a reason:"
        )
        yield RequestInput(interrupt_id=APPROVAL_INTERRUPT_ID, message=msg)
        return

    # Second pass (after resume): human reply is in ctx.resume_inputs.
    human_reply: str = str(ctx.resume_inputs[APPROVAL_INTERRUPT_ID]).strip()
    decision = "approved" if human_reply.lower().startswith("approve") else "rejected"
    reason = human_reply if decision == "rejected" else "Approved by human reviewer."

    yield Event(
        output={
            "expense": expense,
            "risk_assessment": node_input,
            "decision": decision,
            "reason": reason,
        },
        content=types.Content(
            role="model",
            parts=[types.Part.from_text(
                text=f"👤 Human replied: \"{human_reply}\" → decision: {decision}"
            )],
        ),
    )


# ---------------------------------------------------------------------------
# Node 5 — record_outcome  (terminal — review path)
#
# Receives the dict emitted by human_approval_gate and wraps it in a typed
# ApprovalOutcome for downstream consumers (Pub/Sub, BigQuery, etc.).
# ---------------------------------------------------------------------------


def record_outcome(node_input: dict) -> Event:
    """Persist the final human decision and emit the canonical outcome record."""
    outcome = ApprovalOutcome(
        expense=node_input["expense"],
        decision=node_input["decision"],
        reason=node_input["reason"],
        reviewed_by="human",
        risk_assessment=node_input.get("risk_assessment"),
    )
    icon = "✅" if outcome.decision == "approved" else "❌"
    return Event(
        output=outcome.model_dump(),
        content=types.Content(
            role="model",
            parts=[types.Part.from_text(
                text=(
                    f"{icon} Outcome recorded\n"
                    f"  Decision  : {outcome.decision.upper()}\n"
                    f"  Reason    : {outcome.reason}\n"
                    f"  Reviewed  : by human"
                )
            )],
        ),
    )


# ---------------------------------------------------------------------------
# Workflow graph
# ---------------------------------------------------------------------------

expense_workflow = Workflow(
    name="expense_approval_workflow",
    description=(
        "Ambient expense-approval agent. "
        "Auto-approves low-value expenses instantly; "
        "routes high-value ones through security screening, "
        "LLM risk review, then human approval."
    ),
    edges=[
        # ── Entry ──────────────────────────────────────────────────────────
        ("START", parse_expense),
        (parse_expense, route_expense),

        # ── Threshold fork ─────────────────────────────────────────────────
        (route_expense, {
            "auto_approve": auto_approve,        # amount < threshold
            "review": security_checkpoint,       # amount >= threshold
        }),

        # ── Security fork ──────────────────────────────────────────────────
        (security_checkpoint, {
            "clean": llm_review,                 # no injection → LLM reviews
            "injection": flag_injection,         # injection → bypass LLM
        }),

        # ── Both paths converge on human approval ──────────────────────────
        (llm_review, human_approval_gate),
        (flag_injection, human_approval_gate),
        (human_approval_gate, record_outcome),
    ],
)
