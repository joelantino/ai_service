# Node.js ↔ Python AI Integration Guide

## How Pieces Connect

```
PostgreSQL
    │
    └─ Node.js Domain Module (e.g. bookingService.js)
            │  "booking just completed"
            ▼
       ai_queue.js  →  BullMQ (Redis)  →  ai_worker.js
                                               │
                                       ai_client.js  ──HTTP──▶  Python FastAPI
                                               │                  /trust-score
                                               │                  /fraud-check
                                               │                  /ticket-classify
                            ai_schemas.js (Zod validate)
                                               │
                                          PostgreSQL
                               (provider_trust_scores,
                                provider_risk_flags,
                                ticket_ai_suggestions)
```

## Files

| File | What it does |
|------|--------------|
| `ai_queue.js` | **Producers** — domain modules enqueue jobs here |
| `ai_worker.js` | **Consumer** — BullMQ worker, processes all 3 job types |
| `ai_client.js` | HTTP client for calling Python service |
| `ai_schemas.js` | Zod schemas — validates every AI response before DB write |
| `001_ai_tables.sql` | PostgreSQL migration — run once |

---

## Setup

### 1. Run the SQL migration
```sql
-- In your migration runner:
\i node_integration/001_ai_tables.sql
```

### 2. Copy files into Node.js project
```
src/
├── workers/
│   └── ai_worker.js      ← copy here
├── ai/
│   ├── ai_queue.js       ← copy here
│   ├── ai_client.js      ← copy here
│   └── ai_schemas.js     ← copy here
```

### 3. Environment variables
Add to your `.env`:
```env
AI_SERVICE_URL=http://localhost:8000    # Python FastAPI URL
AI_SERVICE_API_KEY=your-secret-key     # Must match Python AI_SERVICE_API_KEY
AI_TIMEOUT_MS=500                      # Timeout for structured models
REDIS_HOST=127.0.0.1
REDIS_PORT=6379
```

### 4. Start the AI worker process
```bash
RUN_AI_WORKER=true node src/workers/ai_worker.js
```
Run this as a **separate process** from your API server.

---

## How to Use in Domain Modules

### After booking COMPLETED → recompute trust score

```js
import { enqueueAITrustRecompute } from '../ai/ai_queue.js';

// Inside bookingService.completeBooking():
async function completeBooking(bookingId) {
  // 1. Update booking state machine (your existing logic)
  await updateBookingStatus(bookingId, 'COMPLETED');

  // 2. Compute features from DB
  const provider = await getProviderWithStats(booking.provider_account_id);
  const features = {
    account_age_days:  daysSince(provider.created_at),
    completed_jobs:    provider.completed_jobs_count,
    avg_rating:        provider.avg_rating,
    cancellation_rate: provider.cancellation_rate,
    complaint_ratio:   provider.complaint_ratio,
    punctuality_score: provider.punctuality_score,
  };

  // 3. Enqueue — fire and forget (non-blocking)
  await enqueueAITrustRecompute({
    provider_account_id: booking.provider_account_id,
    ...features,
  });
}
```

### After complaint raised → check fraud

```js
import { enqueueAIFraudCheck } from '../ai/ai_queue.js';

async function onComplaintRaised(providerId) {
  const stats = await getProviderBehaviorStats(providerId);

  await enqueueAIFraudCheck({
    provider_account_id: providerId,
    trigger_event:       'complaint_spike',
    rating_count:        stats.rating_count,
    cancellation_rate:   stats.cancellation_rate,
    complaint_ratio:     stats.complaint_ratio,
    price_variation:     stats.price_variation,
    booking_frequency:   stats.booking_frequency,
    refund_request_rate: stats.refund_request_rate,
    review_spike_ratio:  stats.review_spike_ratio,
    rating_change_rate:  stats.rating_change_rate,
  });
}
```

### After ticket created → classify

```js
import { enqueueAITicketClassify } from '../ai/ai_queue.js';

async function onTicketCreated(ticketId, rawText) {
  // Strip PII before sending to AI
  const sanitizedText = stripPII(rawText); // your existing sanitizer

  await enqueueAITicketClassify({
    ticket_id: ticketId,
    text:      sanitizedText,
  });
  // AI suggestion stored in ticket_ai_suggestions
  // Admin sees it and accepts/rejects — ticket status NOT changed automatically
}
```

### Reading trust score at booking screen

Trust score is precomputed — query directly, no AI call:

```js
// In your provider listing query:
SELECT
  pp.*,
  pts.score          AS trust_score,
  pts.model_version  AS trust_model_version,
  pts.computed_at    AS trust_computed_at
FROM provider_profiles pp
LEFT JOIN provider_trust_scores pts
  ON pts.provider_account_id = pp.account_id
WHERE pp.offering_category = $1
ORDER BY pts.score DESC NULLS LAST
LIMIT 20;
```

---

## Security Rules

| Rule | Implementation |
|------|----------------|
| No PII to AI | Strip phone/address before enqueuing ticket text |
| API key auth | `X-AI-Service-Key` header sent by `ai_client.js` |
| Response validation | Every AI response passes Zod before DB write |
| Model version logged | All DB inserts include `model_version` column |
| AI never blocks state | Worker only writes to AI tables, never to `bookings`/`payments` |
| Human in the loop | Fraud flags = `PENDING` review; ticket suggestions need admin accept |

---

## Booking Screen Trust Score Flow

```
1. Event triggers (booking completed / complaint / rating)
2. Node enqueues AI_TRUST_RECOMPUTE (non-blocking)
3. AI worker calls /trust-score
4. Upserts provider_trust_scores.score
5. Next booking search query uses stored score → instant sort
```

> ⚠️ Trust score is NEVER computed live during a booking request.
> The score used is always the last precomputed value.
