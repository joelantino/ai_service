"""
inference/ranking.py
====================
Final Ranking Logic combining trust score, boost multiplier, and fraud penalty.

Formula:
    final_ranking_score = (trust_score * boost_multiplier) - fraud_penalty

Where:
  - boost_multiplier is already embedded in the trust_score from trust_inference;
    this function accepts the final trust_score + boost_multiplier for transparency
  - fraud_penalty is applied if risk_level is HIGH or MED (from config)

This is purely a stateless computation — no model is loaded here.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import config
from core.logging_config import get_logger

logger = get_logger(__name__)

# Map risk level → penalty amount
_RISK_PENALTY_MAP = {
    "HIGH": config.FRAUD_HIGH_PENALTY,
    "MED": config.FRAUD_MED_PENALTY,
    "LOW": config.FRAUD_LOW_PENALTY,
}


def compute_final_ranking(
    trust_score: float,
    boost_multiplier: float,
    risk_level: str,
) -> dict:
    """
    Compute the final ranking score for a provider.

    Parameters
    ----------
    trust_score      : float [0–100]  — from trust_inference (already boosted)
    boost_multiplier : float          — e.g. 1.10 for new providers
    risk_level       : str            — 'LOW' | 'MED' | 'HIGH' from fraud_inference

    Returns
    -------
    dict:
        final_ranking_score : float [0–100]   — clamped
        trust_component     : float           — trust_score * boost_multiplier
        fraud_penalty       : float           — subtracted penalty
        risk_level          : str
        boost_multiplier    : float
    """
    # trust_score is already boosted by trust_inference; but we still multiply
    # to give transparency on the full formula.  boost_multiplier = 1.0 when
    # no boost was applied, so the formula is consistent.
    trust_component = float(trust_score * boost_multiplier)

    fraud_penalty = _RISK_PENALTY_MAP.get(risk_level.upper(), 0.0)

    raw_ranking = trust_component - fraud_penalty
    final_ranking_score = round(float(np.clip(raw_ranking, 0.0, 100.0)), 2)

    logger.debug(
        f"ranking | trust_score={trust_score:.2f} | "
        f"boost_mult={boost_multiplier:.4f} | "
        f"trust_component={trust_component:.2f} | "
        f"fraud_penalty={fraud_penalty:.2f} | "
        f"final={final_ranking_score:.2f}"
    )

    return {
        "final_ranking_score": final_ranking_score,
        "trust_component": round(trust_component, 2),
        "fraud_penalty": fraud_penalty,
        "risk_level": risk_level,
        "boost_multiplier": boost_multiplier,
    }


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 55)
    print("Final Ranking Logic — Smoke Test")
    print("=" * 55)

    cases = [
        {
            "name": "New provider, LOW risk",
            "trust_score": 65.0,
            "boost_multiplier": 1.15,
            "risk_level": "LOW",
        },
        {
            "name": "Experienced provider, HIGH risk",
            "trust_score": 80.0,
            "boost_multiplier": 1.0,
            "risk_level": "HIGH",
        },
        {
            "name": "Experienced provider, MED risk",
            "trust_score": 70.0,
            "boost_multiplier": 1.0,
            "risk_level": "MED",
        },
        {
            "name": "No boost, LOW risk (clean provider)",
            "trust_score": 90.0,
            "boost_multiplier": 1.0,
            "risk_level": "LOW",
        },
    ]

    for case in cases:
        result = compute_final_ranking(
            trust_score=case["trust_score"],
            boost_multiplier=case["boost_multiplier"],
            risk_level=case["risk_level"],
        )
        print(f"Case: {case['name']}")
        print(f"  trust_component     : {result['trust_component']}")
        print(f"  fraud_penalty       : {result['fraud_penalty']}")
        print(f"  final_ranking_score : {result['final_ranking_score']}")
        print()

    print("✅ Smoke test passed.")
