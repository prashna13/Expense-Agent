"""
Configuration for the ambient expense-approval agent.

Override defaults via environment variables (or .env):
  EXPENSE_AUTO_APPROVE_THRESHOLD   (float, default 100.0)
  EXPENSE_REVIEW_MODEL             (str,   default "gemini-3.1-flash-lite")
"""

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class ExpenseAgentConfig:
    # Dollar amount below which an expense is auto-approved without LLM involvement.
    auto_approve_threshold: float
    # Gemini model used only for the risk-review step on high-value expenses.
    review_model: str


cfg = ExpenseAgentConfig(
    auto_approve_threshold=float(
        os.getenv("EXPENSE_AUTO_APPROVE_THRESHOLD", "100.0")
    ),
    review_model=os.getenv("EXPENSE_REVIEW_MODEL", "gemini-3.1-flash-lite"),
)
