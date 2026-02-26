/**
 * ai_worker.js
 * ============
 * BullMQ worker that processes all AI-related jobs from the aiQueue.
 *
 * Job types:
 *   AI_TRUST_RECOMPUTE  — Recompute trust score for one provider
 *   AI_FRAUD_CHECK      — Check anomalous behavior for one provider
 *   AI_TICKET_CLASSIFY  — Classify a support ticket description
 *
 * This worker:
 *   1. Validates job payload with Zod
 *   2. Fetches required data from PostgreSQL (via TypeORM)
 *   3. Calls Python AI service via ai_client.js
 *   4. Validates AI response with Zod schemas
 *   5. Updates PostgreSQL transactionally
 *
 * AI is advisory only. This worker NEVER changes booking/payment state.
 *
 * Start this process separately from the API server:
 *   node src/workers/ai_worker.js
 */

import { Worker, QueueEvents } from 'bullmq';
import { z } from 'zod';
import { AppDataSource } from '../db/data_source.js';  // your TypeORM datasource
import { callFraudCheck, callTrustScore, callTicketClassify } from './ai_client.js';
import logger from '../logger.js'; // your Pino logger

const REDIS_CONNECTION = {
    host: process.env.REDIS_HOST || '127.0.0.1',
    port: parseInt(process.env.REDIS_PORT || '6379', 10),
};

// ---------------------------------------------------------------------------
// Job Payload Schemas (Zod) — validated BEFORE calling AI
// ---------------------------------------------------------------------------

const TrustRecomputePayload = z.object({
    provider_account_id: z.string().uuid(),
    // Features computed by Node from PostgreSQL
    account_age_days: z.number().nonneg(),
    completed_jobs: z.number().nonneg(),
    avg_rating: z.number().min(1).max(5),
    cancellation_rate: z.number().min(0).max(1),
    complaint_ratio: z.number().min(0).max(1),
    punctuality_score: z.number().min(0).max(1),
});

const FraudCheckPayload = z.object({
    provider_account_id: z.string().uuid(),
    trigger_event: z.enum(['booking_spike', 'complaint_spike', 'rating_anomaly', 'extra_charge_spike']),
    // Features computed by Node from PostgreSQL — NO PII
    rating_count: z.number().nonneg(),
    cancellation_rate: z.number().min(0).max(1),
    complaint_ratio: z.number().min(0).max(1),
    price_variation: z.number().nonneg(),
    booking_frequency: z.number().nonneg(),
    refund_request_rate: z.number().min(0).max(1),
    review_spike_ratio: z.number().min(0).max(1),
    rating_change_rate: z.number().min(0).max(1),
});

const TicketClassifyPayload = z.object({
    ticket_id: z.string().uuid(),
    // Plain text only — no PII (phone numbers / addresses stripped by caller)
    text: z.string().min(5).max(2000),
});

// ---------------------------------------------------------------------------
// Job Handlers
// ---------------------------------------------------------------------------

async function handleTrustRecompute(job) {
    const payload = TrustRecomputePayload.parse(job.data);
    const { provider_account_id, ...features } = payload;

    logger.info({ job: 'AI_TRUST_RECOMPUTE', provider_account_id }, 'Processing trust recompute');

    const aiResult = await callTrustScore(features);

    const db = AppDataSource.manager;

    // Upsert provider_trust_scores — atomic, no race conditions
    await db.query(
        `INSERT INTO provider_trust_scores (
        provider_account_id, score, base_score, boost_applied,
        boost_multiplier, final_ranking_score, model_version,
        computed_at, ai_latency_ms
      )
      VALUES ($1, $2, $3, $4, $5, $6, $7, NOW(), $8)
      ON CONFLICT (provider_account_id) DO UPDATE SET
        score               = EXCLUDED.score,
        base_score          = EXCLUDED.base_score,
        boost_applied       = EXCLUDED.boost_applied,
        boost_multiplier    = EXCLUDED.boost_multiplier,
        final_ranking_score = EXCLUDED.final_ranking_score,
        model_version       = EXCLUDED.model_version,
        computed_at         = EXCLUDED.computed_at,
        ai_latency_ms       = EXCLUDED.ai_latency_ms`,
        [
            provider_account_id,
            aiResult.prediction.score,
            aiResult.prediction.base_score ?? null,
            aiResult.prediction.boost_applied ?? false,
            aiResult.prediction.boost_multiplier ?? 1.0,
            aiResult.prediction.final_ranking_score ?? null,
            aiResult.model_version,
            aiResult.latency_ms,
        ],
    );

    logger.info(
        { provider_account_id, score: aiResult.prediction.score, model_version: aiResult.model_version },
        'Trust score updated'
    );

    return { provider_account_id, score: aiResult.prediction.score };
}

async function handleFraudCheck(job) {
    const payload = FraudCheckPayload.parse(job.data);
    const { provider_account_id, trigger_event, ...features } = payload;

    logger.info({ job: 'AI_FRAUD_CHECK', provider_account_id, trigger_event }, 'Processing fraud check');

    const aiResult = await callFraudCheck(features);

    const db = AppDataSource.manager;

    // Always INSERT — provider_risk_flags is an immutable audit log
    await db.query(
        `INSERT INTO provider_risk_flags (
        provider_account_id, risk_score, risk_level, explanation_vector,
        model_version, trigger_event, ai_latency_ms, flagged_at
      )
      VALUES ($1, $2, $3, $4, $5, $6, $7, NOW())`,
        [
            provider_account_id,
            aiResult.prediction.risk_score,
            aiResult.prediction.risk_level,
            JSON.stringify(aiResult.prediction.explanation_vector ?? {}),
            aiResult.model_version,
            trigger_event,
            aiResult.latency_ms,
        ],
    );

    // If HIGH risk: log prominently so admin dashboards pick it up
    if (aiResult.prediction.risk_level === 'HIGH') {
        logger.warn(
            {
                provider_account_id,
                risk_level: 'HIGH',
                risk_score: aiResult.prediction.risk_score,
                trigger_event,
                model_version: aiResult.model_version,
            },
            '🚨 HIGH risk provider flagged — pending admin review'
        );
    } else {
        logger.info(
            { provider_account_id, risk_level: aiResult.prediction.risk_level, model_version: aiResult.model_version },
            'Fraud check complete'
        );
    }

    // Advisory only — this worker does NOT block the provider or change booking state
    return {
        provider_account_id,
        risk_level: aiResult.prediction.risk_level,
        risk_score: aiResult.prediction.risk_score,
    };
}

async function handleTicketClassify(job) {
    const payload = TicketClassifyPayload.parse(job.data);
    const { ticket_id, text } = payload;

    logger.info({ job: 'AI_TICKET_CLASSIFY', ticket_id }, 'Processing ticket classification');

    const aiResult = await callTicketClassify(text);

    const db = AppDataSource.manager;

    // Insert AI suggestion — admin must accept/reject, ticket status unchanged
    await db.query(
        `INSERT INTO ticket_ai_suggestions (
        ticket_id, suggested_category, severity_score, confidence,
        per_class_confidence, inference_mode, model_version, ai_latency_ms
      )
      VALUES ($1, $2, $3, $4, $5, $6, $7, $8)`,
        [
            ticket_id,
            aiResult.prediction.category,
            aiResult.prediction.severity_score,
            aiResult.confidence,
            JSON.stringify(aiResult.prediction.per_class_confidence ?? {}),
            aiResult.prediction.inference_mode ?? 'unknown',
            aiResult.model_version,
            aiResult.latency_ms,
        ],
    );

    logger.info(
        {
            ticket_id,
            category: aiResult.prediction.category,
            severity_score: aiResult.prediction.severity_score,
            model_version: aiResult.model_version,
        },
        'Ticket AI suggestion stored — pending admin review'
    );

    return { ticket_id, category: aiResult.prediction.category };
}

// ---------------------------------------------------------------------------
// Worker Setup
// ---------------------------------------------------------------------------

const JOB_HANDLERS = {
    AI_TRUST_RECOMPUTE: handleTrustRecompute,
    AI_FRAUD_CHECK: handleFraudCheck,
    AI_TICKET_CLASSIFY: handleTicketClassify,
};

export function startAIWorker() {
    const worker = new Worker(
        'aiQueue',
        async (job) => {
            const handler = JOB_HANDLERS[job.name];
            if (!handler) {
                throw new Error(`Unknown AI job type: ${job.name}`);
            }
            return handler(job);
        },
        {
            connection: REDIS_CONNECTION,
            concurrency: 5,          // process up to 5 jobs in parallel
            limiter: {
                max: 10,           // max 10 jobs
                duration: 1000,         // per second (rate limit to protect AI service)
            },
        },
    );

    worker.on('completed', (job, result) => {
        logger.info({ jobName: job.name, jobId: job.id, result }, 'AI job completed');
    });

    worker.on('failed', (job, err) => {
        logger.error({ jobName: job?.name, jobId: job?.id, err: err.message }, 'AI job failed');
    });

    worker.on('error', (err) => {
        logger.error({ err: err.message }, 'AI worker error');
    });

    logger.info({ queue: 'aiQueue', concurrency: 5 }, '✅ AI Worker started');
    return worker;
}

// ---------------------------------------------------------------------------
// Direct start (if run as a standalone process)
// ---------------------------------------------------------------------------
if (process.env.RUN_AI_WORKER === 'true') {
    await AppDataSource.initialize();
    startAIWorker();
}
