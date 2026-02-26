/**
 * ai_schemas.js
 * =============
 * Zod validation schemas for AI service responses.
 * Node.js backend MUST validate all AI responses against these
 * before writing anything to PostgreSQL.
 *
 * Import: import { FraudResponseSchema, TrustResponseSchema, TicketResponseSchema } from './ai_schemas.js';
 */

import { z } from 'zod';

// ---------------------------------------------------------------------------
// Base — mandatory envelope (same shape for all endpoints)
// ---------------------------------------------------------------------------
const AIEnvelopeSchema = z.object({
  model_name:    z.string().min(1),
  model_version: z.string().regex(/^\d+\.\d+\.\d+$/, 'Must be semver like 1.0.0'),
  prediction:    z.record(z.unknown()),
  confidence:    z.number().min(0).max(1),
  latency_ms:    z.number().int().nonneg(),
});

// ---------------------------------------------------------------------------
// POST /fraud-check → AI_FRAUD_CHECK job
// ---------------------------------------------------------------------------
const FraudPredictionSchema = z.object({
  risk_score:         z.number().min(0).max(1),
  risk_level:         z.enum(['LOW', 'MED', 'HIGH']),
  explanation_vector: z.record(z.number()).optional(), // {feature: deviation_score}
});

export const FraudResponseSchema = AIEnvelopeSchema.extend({
  model_name: z.literal('fraud_detection'),
  prediction: FraudPredictionSchema,
});

// ---------------------------------------------------------------------------
// POST /trust-score → AI_TRUST_RECOMPUTE job
// ---------------------------------------------------------------------------
const TrustPredictionSchema = z.object({
  score:               z.number().min(0).max(100),   // stored in provider_trust_scores.score
  base_score:          z.number().min(0).max(100).optional(),
  boost_multiplier:    z.number().min(1).max(2).optional(),
  boost_applied:       z.boolean().optional(),
  final_ranking_score: z.number().min(0).max(100).optional(),
});

export const TrustResponseSchema = AIEnvelopeSchema.extend({
  model_name: z.literal('trust_scoring'),
  prediction: TrustPredictionSchema,
});

// ---------------------------------------------------------------------------
// POST /ticket-classify → AI_TICKET_CLASSIFY job
// ---------------------------------------------------------------------------
const COMPLAINT_CATEGORIES = ['Financial Abuse', 'Service Delay', 'Misconduct', 'Minor Complaint'];

const TicketPredictionSchema = z.object({
  category:            z.enum(COMPLAINT_CATEGORIES),
  severity_score:      z.number().min(0).max(1),
  per_class_confidence: z.record(z.number()).optional(),
  inference_mode:      z.enum(['bert', 'rule_based_fallback']).optional(),
});

export const TicketResponseSchema = AIEnvelopeSchema.extend({
  model_name: z.literal('complaint_classification'),
  prediction: TicketPredictionSchema,
});

// ---------------------------------------------------------------------------
// Generic parse helper — throws ZodError with full details on failure
// ---------------------------------------------------------------------------
export function parseAIResponse(schema, rawResponse) {
  return schema.parse(rawResponse);
}
