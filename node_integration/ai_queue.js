/**
 * ai_queue.js
 * ===========
 * BullMQ queue producer — used by Node.js domain modules to enqueue AI jobs.
 *
 * Usage in domain modules (e.g. bookingService.js):
 *
 *   import { enqueueAITrustRecompute, enqueueAIFraudCheck } from './ai_queue.js';
 *
 *   // After booking COMPLETED:
 *   await enqueueAITrustRecompute({ provider_account_id, ...features });
 *
 *   // After booking spike detected:
 *   await enqueueAIFraudCheck({ provider_account_id, trigger_event: 'booking_spike', ...features });
 *
 *   // After ticket created:
 *   await enqueueAITicketClassify({ ticket_id, text: sanitizedText });
 */

import { Queue } from 'bullmq';

const REDIS_CONNECTION = {
    host: process.env.REDIS_HOST || '127.0.0.1',
    port: parseInt(process.env.REDIS_PORT || '6379', 10),
};

const aiQueue = new Queue('aiQueue', {
    connection: REDIS_CONNECTION,
    defaultJobOptions: {
        attempts: 3,
        backoff: { type: 'exponential', delay: 2000 },
        removeOnComplete: { count: 500 },
        removeOnFail: { count: 500 },
    },
});

// ---------------------------------------------------------------------------

/**
 * Enqueue AI_TRUST_RECOMPUTE job.
 * Called after: booking completed, rating added, complaint raised.
 *
 * @param {object} payload - Must include provider_account_id + all 6 trust features
 */
export async function enqueueAITrustRecompute(payload) {
    return aiQueue.add('AI_TRUST_RECOMPUTE', payload, {
        jobId: `trust-${payload.provider_account_id}-${Date.now()}`,
    });
}

/**
 * Enqueue AI_FRAUD_CHECK job.
 * Called after: booking spike, complaint spike, rating anomaly, extra charge spike.
 *
 * @param {object} payload - Must include provider_account_id + trigger_event + 8 fraud features
 */
export async function enqueueAIFraudCheck(payload) {
    return aiQueue.add('AI_FRAUD_CHECK', payload, {
        // Deduplicate: same provider + same trigger within 1 min = one check only
        jobId: `fraud-${payload.provider_account_id}-${payload.trigger_event}-${Math.floor(Date.now() / 60000)}`,
    });
}

/**
 * Enqueue AI_TICKET_CLASSIFY job.
 * Called immediately after a ticket is created.
 *
 * @param {object} payload - { ticket_id, text } — text must be pre-sanitized (no PII)
 */
export async function enqueueAITicketClassify(payload) {
    return aiQueue.add('AI_TICKET_CLASSIFY', payload, {
        jobId: `ticket-${payload.ticket_id}`,  // one classification per ticket
    });
}

export { aiQueue };
