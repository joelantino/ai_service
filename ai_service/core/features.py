"""
core/features.py
================
Single source of truth for feature lists shared between training and inference.
Importing from here guarantees that feature ordering is ALWAYS consistent.
"""

from config import FRAUD_FEATURES, TRUST_FEATURES, COMPLAINT_LABELS

__all__ = ["FRAUD_FEATURES", "TRUST_FEATURES", "COMPLAINT_LABELS"]
