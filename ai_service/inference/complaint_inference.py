"""
inference/complaint_inference.py
================================
Production inference module for Complaint Classification.

Two modes:
  1. BERT mode   — loads fine-tuned model from models/complaint_bert/
                   (available after running train_complaint.py)
  2. Fallback    — rule-based keyword classifier (active when BERT model
                   not yet trained — Option A as selected by operator)

Models are loaded ONCE at service startup via load_complaint_model().
predict_complaint() is stateless and idempotent.

Smoke test (run directly):
    cd ai_service
    py inference/complaint_inference.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import re
import config
from core.logging_config import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Module-level model cache
# ---------------------------------------------------------------------------
_tokenizer = None
_bert_model = None
_use_bert = False   # False → rule-based fallback


def load_complaint_model() -> None:
    """
    Try to load the fine-tuned BERT model.
    Falls back gracefully to rule-based classifier if model not found.
    Called ONCE at FastAPI startup.
    """
    global _tokenizer, _bert_model, _use_bert

    model_dir = config.COMPLAINT_MODEL_PATH

    # Check if fine-tuned model exists
    config_file = model_dir / "config.json"
    if not config_file.exists():
        logger.warning(
            f"BERT model not found at {model_dir}. "
            "Using rule-based fallback classifier. "
            "Run py training/train_complaint.py to enable BERT inference."
        )
        _use_bert = False
        return

    try:
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification

        _tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        _bert_model = AutoModelForSequenceClassification.from_pretrained(str(model_dir))
        _bert_model.eval()
        _use_bert = True

        logger.info(
            f"BERT complaint model loaded | version={config.COMPLAINT_MODEL_VERSION} | "
            f"path={model_dir}"
        )
    except Exception as e:
        logger.warning(
            f"Failed to load BERT model: {e}. Using rule-based fallback."
        )
        _use_bert = False


def _rule_based_classify(text: str) -> dict:
    """
    Keyword-based fallback classifier.
    Returns same structure as BERT prediction.
    Not a replacement for BERT — used in development only.
    """
    text_lower = text.lower()
    scores = {}

    for label, keywords in config.COMPLAINT_RULE_KEYWORDS.items():
        score = sum(1 for kw in keywords if kw in text_lower)
        scores[label] = score

    # Pick highest scoring label
    best_label = max(scores, key=lambda k: scores[k])
    total_hits = sum(scores.values())

    if total_hits == 0:
        # Default when no keywords match
        best_label = "Minor Complaint"
        confidence = 0.40
    else:
        # Soft confidence: proportion of hits for winning class
        confidence = min(scores[best_label] / max(total_hits, 1), 1.0)
        # Calibrate: rule-based max confidence is 0.75 (honest about uncertainty)
        confidence = round(min(confidence * 0.75 + 0.10, 0.75), 4)

    per_class_conf = {
        label: round(scores[label] / max(total_hits, 1), 4)
        for label in config.COMPLAINT_LABELS
    }

    severity_weight = config.COMPLAINT_SEVERITY_WEIGHTS.get(best_label, 0.5)
    severity_score = round(float(severity_weight * confidence), 4)

    logger.debug(
        f"rule_classify | label={best_label} | conf={confidence:.4f} | "
        f"severity={severity_score:.4f}"
    )

    return {
        "category": best_label,
        "confidence": confidence,
        "severity_score": severity_score,
        "per_class_confidence": per_class_conf,
        "inference_mode": "rule_based_fallback",
        "model_version": config.COMPLAINT_MODEL_VERSION,
    }


def _bert_classify(text: str) -> dict:
    """Run BERT inference and return structured prediction."""
    import torch
    import torch.nn.functional as F

    inputs = _tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=config.COMPLAINT_MAX_LENGTH,
        padding=True,
    )

    with torch.no_grad():
        outputs = _bert_model(**inputs)
        logits = outputs.logits
        probs = F.softmax(logits, dim=-1)[0]

    predicted_class_id = int(torch.argmax(probs).item())
    predicted_label = config.COMPLAINT_ID2LABEL[predicted_class_id]
    confidence = round(float(probs[predicted_class_id].item()), 4)

    per_class_conf = {
        config.COMPLAINT_ID2LABEL[i]: round(float(probs[i].item()), 4)
        for i in range(len(config.COMPLAINT_LABELS))
    }

    severity_weight = config.COMPLAINT_SEVERITY_WEIGHTS.get(predicted_label, 0.5)
    severity_score = round(float(severity_weight * confidence), 4)

    logger.debug(
        f"bert_classify | label={predicted_label} | conf={confidence:.4f} | "
        f"severity={severity_score:.4f} | model_version={config.COMPLAINT_MODEL_VERSION}"
    )

    return {
        "category": predicted_label,
        "confidence": confidence,
        "severity_score": severity_score,
        "per_class_confidence": per_class_conf,
        "inference_mode": "bert",
        "model_version": config.COMPLAINT_MODEL_VERSION,
    }


def predict_complaint(text: str) -> dict:
    """
    Classify a complaint text into one of the defined categories.

    Parameters
    ----------
    text : The complaint text (max 2000 chars)

    Returns
    -------
    dict:
        category             : str  (one of COMPLAINT_LABELS)
        confidence           : float [0.0, 1.0]
        severity_score       : float [0.0, 1.0]  (base_weight × confidence)
        per_class_confidence : dict  {label: float}
        inference_mode       : str  'bert' | 'rule_based_fallback'
        model_version        : str
    """
    if not text or not text.strip():
        return {
            "category": "Minor Complaint",
            "confidence": 0.0,
            "severity_score": 0.0,
            "per_class_confidence": {label: 0.0 for label in config.COMPLAINT_LABELS},
            "inference_mode": "rule_based_fallback",
            "model_version": config.COMPLAINT_MODEL_VERSION,
        }

    # Trim to max length
    text = text[:2000].strip()

    if _use_bert:
        return _bert_classify(text)
    else:
        return _rule_based_classify(text)


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 55)
    print("Complaint Inference — Smoke Test")
    print("=" * 55)

    print("Loading model...")
    load_complaint_model()
    mode = "BERT" if _use_bert else "Rule-Based Fallback"
    print(f"✓ Model loaded | Mode: {mode}\n")

    test_cases = [
        "The caregiver stole money from my elderly mother's wallet.",
        "The provider arrived 3 hours late and gave no apology.",
        "The caregiver was rude and verbally aggressive.",
        "I'm slightly unhappy with how the house was cleaned today.",
        "Everything was fine but the caregiver forgot to water the plants.",
    ]

    for text in test_cases:
        result = predict_complaint(text)
        print(f"Text: \"{text[:60]}...\"")
        print(f"  category       : {result['category']}")
        print(f"  confidence     : {result['confidence']}")
        print(f"  severity_score : {result['severity_score']}")
        print(f"  inference_mode : {result['inference_mode']}")
        print()

    print("✅ Smoke test passed.")
