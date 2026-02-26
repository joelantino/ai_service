-- ============================================================
-- AI Tables Migration
-- Senior Care Marketplace Platform
-- Run ONCE before enabling AI worker
-- ============================================================

-- --------------------------------------------------------
-- provider_trust_scores
-- Stores precomputed trust scores for providers.
-- Updated by AI worker after AI_TRUST_RECOMPUTE job.
-- Used by booking screen to sort providers instantly.
-- --------------------------------------------------------
CREATE TABLE IF NOT EXISTS provider_trust_scores (
    provider_account_id   UUID        NOT NULL PRIMARY KEY,
    score                 NUMERIC(5,2) NOT NULL CHECK (score >= 0 AND score <= 100),
    base_score            NUMERIC(5,2),
    boost_applied         BOOLEAN     NOT NULL DEFAULT FALSE,
    boost_multiplier      NUMERIC(4,3) NOT NULL DEFAULT 1.0,
    final_ranking_score   NUMERIC(5,2),
    model_version         VARCHAR(20) NOT NULL,
    computed_at           TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    ai_latency_ms         INT,

    CONSTRAINT fk_trust_account
        FOREIGN KEY (provider_account_id)
        REFERENCES accounts(id)
        ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_trust_scores_score
    ON provider_trust_scores(score DESC);

CREATE INDEX IF NOT EXISTS idx_trust_scores_computed
    ON provider_trust_scores(computed_at DESC);

-- --------------------------------------------------------
-- provider_risk_flags
-- Stores fraud detection results per provider.
-- Immutable audit log — new row per detection event.
-- Node.js takes action based on risk_level (advisory only).
-- --------------------------------------------------------
CREATE TABLE IF NOT EXISTS provider_risk_flags (
    id                    UUID        NOT NULL PRIMARY KEY DEFAULT gen_random_uuid(),
    provider_account_id   UUID        NOT NULL,
    risk_score            NUMERIC(4,3) NOT NULL CHECK (risk_score >= 0 AND risk_score <= 1),
    risk_level            VARCHAR(4)  NOT NULL CHECK (risk_level IN ('LOW', 'MED', 'HIGH')),
    explanation_vector    JSONB,                      -- {feature: deviation_score}
    model_version         VARCHAR(20) NOT NULL,
    trigger_event         VARCHAR(50),               -- 'booking_spike' | 'complaint_spike' | etc.
    reviewed_by_admin_id  UUID,                      -- NULL until human reviews
    review_status         VARCHAR(20) DEFAULT 'PENDING' CHECK (
        review_status IN ('PENDING', 'DISMISSED', 'ACTIONED')
    ),
    ai_latency_ms         INT,
    flagged_at            TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    CONSTRAINT fk_risk_account
        FOREIGN KEY (provider_account_id)
        REFERENCES accounts(id)
        ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_risk_flags_provider
    ON provider_risk_flags(provider_account_id, flagged_at DESC);

CREATE INDEX IF NOT EXISTS idx_risk_flags_level
    ON provider_risk_flags(risk_level)
    WHERE review_status = 'PENDING';

-- --------------------------------------------------------
-- ticket_ai_suggestions
-- Stores AI classification suggestions for support tickets.
-- Node.js writes here; admin sees suggestion and confirms.
-- Does NOT change ticket status automatically.
-- --------------------------------------------------------
CREATE TABLE IF NOT EXISTS ticket_ai_suggestions (
    id                    UUID        NOT NULL PRIMARY KEY DEFAULT gen_random_uuid(),
    ticket_id             UUID        NOT NULL,
    suggested_category    VARCHAR(50) NOT NULL,
    severity_score        NUMERIC(4,3) NOT NULL,
    confidence            NUMERIC(4,3) NOT NULL,
    per_class_confidence  JSONB,
    inference_mode        VARCHAR(30) NOT NULL DEFAULT 'rule_based_fallback',
    model_version         VARCHAR(20) NOT NULL,
    ai_latency_ms         INT,
    accepted_by_admin_id  UUID,                      -- NULL until admin acts
    accepted_at           TIMESTAMPTZ,
    created_at            TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    CONSTRAINT fk_suggestion_ticket
        FOREIGN KEY (ticket_id)
        REFERENCES tickets(id)
        ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_ticket_ai_suggestions_ticket
    ON ticket_ai_suggestions(ticket_id, created_at DESC);
