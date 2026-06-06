"""HR intervention recommendations.

For each flagged employee, we want to suggest a concrete next action. The
mapping is deliberately **structured** — it matches against the top-SHAP
**feature names** (from ``TOP_RISK_FEATURES``), not against the rendered
reason-code phrases. That keeps the rules robust to wording drift: you
can rename ``friendly()`` labels, translate the dashboard, or rephrase
the reason-code template without silently breaking recommendations.
Rules are robust to label/phrase changes but not to feature-selection
changes — if retraining drops a trigger feature, the rule silently falls
through to DEFAULT. See REASON_CODE_TRANSLATION.md §stable-contract.

Rules are ordered: the first rule whose trigger set intersects the
employee's top risk features wins. Rules are trivial to edit; HR can own
this file without needing to touch the ML pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class Rule:
    """A single intervention rule.

    ``triggers`` is a set of raw feature names. ``match_prefix`` allows a
    trigger to match any feature whose name starts with the trigger
    string — reserved for future rule families where enumerating every
    variant is impractical. All current rules use exact matching
    (``match_prefix=False``).
    """

    triggers: frozenset[str]
    suggestion: str
    match_prefix: bool = False


# Ordered — the first matching rule wins. Keep the list short and
# auditable; HR stakeholders should be able to review it at a glance.
RULES: tuple[Rule, ...] = (
    Rule(
        # BASE_SALARY is the raw numeric column after ColumnTransformer prefix-strip
        # (num__BASE_SALARY → BASE_SALARY); BASE_SALARY_VS_PEER is the peer-ratio feature.
        triggers=frozenset({"BASE_SALARY_VS_PEER", "BASE_SALARY"}),
        suggestion="compensation review — candidate earns materially below peer group",
    ),
    Rule(
        triggers=frozenset({"NET_RESIGNED_NEIGHBOURS", "NET_RESIGNED_NEIGHBOUR_RATIO"}),
        suggestion="team-health conversation — cluster of recent departures in employee's network",
    ),
    Rule(
        triggers=frozenset(
            {
                "SICK_LEAVE_3M_OVER_SICK_LEAVE_6M",
                "SICK_LEAVE_6M_VS_PEER",
                "LEAVE_MIX_SICK_SHARE_3M",
            }
        ),
        suggestion="wellbeing check-in — rising sick-leave pattern",
    ),
    Rule(
        triggers=frozenset(
            {
                "TRAINING_HRS_3M_OVER_TRAINING_HRS_6M",
                "TRAINING_HRS_6M_VS_PEER",
                "TRAINING_HRS_PER_TENURE_YR",
            }
        ),
        suggestion="career-development conversation — training engagement has dropped",
    ),
    Rule(
        triggers=frozenset({"INTERNAL_JOB_APPS_6M", "JOB_SEEKING_FLAG"}),
        suggestion="career conversation — employee is exploring internal roles",
    ),
    Rule(
        triggers=frozenset({"PERF_BAND"}),
        suggestion="performance support — discuss goals and recognition",
    ),
)


# No recognised driver matched — a non-directive conversation is the safest
# default when the reason is unclear.
_DEFAULT = "stay-interview — open-ended engagement conversation"


def recommend(reason_codes_df: pd.DataFrame) -> pd.DataFrame:
    """Append a ``SUGGESTED_INTERVENTION`` column to the reason-codes frame.

    The input must carry a ``TOP_RISK_FEATURES`` column produced by
    :func:`hds.modeling.explain.reason_codes`. Each cell is a
    pipe-separated string of raw feature names.
    """
    out = reason_codes_df.copy()
    feature_lists = out.get("TOP_RISK_FEATURES", pd.Series("", index=out.index)).fillna("")
    out["SUGGESTED_INTERVENTION"] = feature_lists.map(_match_rule)
    return out


def _match_rule(features_pipe_separated: str) -> str:
    features = {f for f in features_pipe_separated.split("|") if f}
    if not features:
        return _DEFAULT
    for rule in RULES:
        if _rule_matches(rule, features):
            return rule.suggestion
    return _DEFAULT


def _rule_matches(rule: Rule, features: set[str]) -> bool:
    if not rule.match_prefix:
        return bool(rule.triggers & features)
    return any(f.startswith(t) for t in rule.triggers for f in features)
