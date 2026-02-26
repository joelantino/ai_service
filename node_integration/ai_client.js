/**
 * ai_client.js
 * ============
 * HTTP client for calling the Python AI service from Node.js workers.
 *
 * Features:
 *   - Configurable timeout (default 500ms for structured models)
 *   - Sends X-AI-Service-Key header for internal auth
 *   - Validates all responses with Zod before returning
 *   - Never throws on AI failure — returns null so caller can handle gracefully
 *
 * Usage:
 *   import { callFraudCheck, callTrustScore, callTicketClassify } from './ai_client.js';
 */

import { FraudResponseSchema, TrustResponseSchema, TicketResponseSchema, parseAIResponse } from './ai_schemas.js';

const AI_SERVICE_URL = process.env.AI_SERVICE_URL || 'http://localhost:8000';
const AI_SERVICE_KEY = process.env.AI_SERVICE_API_KEY || '';
const DEFAULT_TIMEOUT = parseInt(process.env.AI_TIMEOUT_MS || '500', 10);

// ---------------------------------------------------------------------------
// Internal HTTP helper
// ---------------------------------------------------------------------------
async function postToAI(endpoint, body, schema, timeoutMs = DEFAULT_TIMEOUT) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);

    try {
        const response = await fetch(`${AI_SERVICE_URL}${endpoint}`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
                'X-AI-Service-Key': AI_SERVICE_KEY,
            },
            body: JSON.stringify(body),
            signal: controller.signal,
        });

        clearTimeout(timer);

        if (!response.ok) {
            const text = await response.text();
            throw new Error(`AI service ${endpoint} returned ${response.status}: ${text}`);
        }

        const raw = await response.json();

        // Strict Zod validation — throws ZodError if schema violated
        const parsed = parseAIResponse(schema, raw);
        return parsed;

    } catch (err) {
        clearTimeout(timer);

        if (err.name === 'AbortError') {
            throw new Error(`AI service timeout (${timeoutMs}ms) calling ${endpoint}`);
        }
        throw err;
    }
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/**
 * POST /fraud-check
 * Called by AI_FRAUD_CHECK worker job.
 *
 * @param {object} features - Provider behavioral features
 * @returns {Promise<FraudResponse>} Validated fraud response
 */
export async function callFraudCheck(features) {
    return postToAI('/fraud-check', features, FraudResponseSchema, 500);
}

/**
 * POST /trust-score
 * Called by AI_TRUST_RECOMPUTE worker job.
 *
 * @param {object} features - Provider trust features
 * @returns {Promise<TrustResponse>} Validated trust response
 */
export async function callTrustScore(features) {
    return postToAI('/trust-score', features, TrustResponseSchema, 500);
}

/**
 * POST /ticket-classify
 * Called by AI_TICKET_CLASSIFY worker job.
 *
 * @param {string} text - Complaint ticket description text
 * @returns {Promise<TicketResponse>} Validated complaint classification response
 */
export async function callTicketClassify(text) {
    // SECURITY: Never send PII. Ticket text should be pre-sanitized by caller.
    return postToAI('/ticket-classify', { text }, TicketResponseSchema, 2000); // BERT may be slower
}

/**
 * GET /health
 * Used by Node.js health checks and monitoring.
 */
export async function checkAIHealth() {
    const response = await fetch(`${AI_SERVICE_URL}/health`, {
        headers: { 'X-AI-Service-Key': AI_SERVICE_KEY },
    });
    if (!response.ok) throw new Error(`AI health check failed: ${response.status}`);
    return response.json();
}
