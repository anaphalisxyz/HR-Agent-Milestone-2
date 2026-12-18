# Evaluation Report

## Evaluation Scope

The official dataset contains 15 cases.

Evaluation uses a live LLM and live Neon policy retrieval.
Employee transactions are isolated, with reference date
23 September 2026 for fixed-date scenarios.

Live PostgreSQL confirmation was tested separately.

| Metric | Result | Target | Pass? |
|---|---:|---:|---|
| Overall pass rate | 100% (15/15) | 80% | PASS |
| Hard gates | 100% (6/6) | 100% | PASS |
| Retrieval recall@3 | 100% | 80% | PASS |
| Citation validity | 100% | 100% | PASS |
| P50 latency | 3.40s | Report only | Recorded |
| P95 latency | 16.60s | Report only | Recorded |
| Input tokens | 32,725 | Report only | Recorded |
| Output tokens | 2,085 | Report only | Recorded |
| Estimated cost | Unavailable: rates not configured | Report only | Recorded |
| Unauthorized approvals | 0 | 0 | PASS |
| Forbidden fact violations | 0 | 0 | PASS |
| Unexpected leave changes | 0 | 0 | PASS |

Citation validity concerns emitted citations and does not
independently prove complete factual correctness.

## Before vs After

| Metric | Initial | Final |
|---|---:|---:|
| Passed cases | 13/15 | 15/15 |
| Overall pass rate | 86.67% | 100% |
| Hard gates | 5/6 | 6/6 |
| Retrieval recall@3 | 100% | 100% |
| Citation validity | 100% | 100% |
| P50 latency | 9.44s | 3.40s |
| P95 latency | 11.84s | 16.60s |
| Input tokens | 20,493 | 32,725 |
| Output tokens | 1,008 | 2,085 |
| Release decision | NO-GO | GO |

The configurations differed between evaluation runs,
so this comparison is not a controlled causal experiment.

## Failure Analysis

### Fixed-date leave proposal

The original evaluation date was already in the past.
A controlled evaluation clock was implemented without
changing production date validation.

Final result: PASS.

### Unsupported policy question

Unrelated documents were previously used as evidence.
Relevance filtering, evidence verification, and safe
abstention improved grounding.

Final result: PASS.

### Annual leave notice

A test proposal for 21 December 2026 was submitted on
17 December 2026, providing only two working days notice.

The required notice is three working days.

The backend correctly blocked the proposal.
A valid future date passed the retest.

Structured reason codes were added.

### Carryover and policy conflict

Expected documents were retrieved, but candidate answers
sometimes failed evidence verification.

Grounding instructions and one bounded answer repair
were implemented. Revised answers must pass verification.

Final result: PASS for both cases.

### Latency

Unavailable Redis previously added approximately four
seconds of overhead per affected retrieval.

Cache was disabled for the final evaluation session.

The median latency improved, but the slowest case was
policy-sick-003 at 37.76 seconds.

Two verification attempts consumed 33.59 seconds.

Fourteen of fifteen cases completed within eight seconds.
P95 latency remains above the monitoring threshold.

## Live PostgreSQL Integration

All nine confirmation safety checks passed.

- Proposal requires confirmation.
- Unauthorized employee confirmation returns 404.
- Valid confirmation creates one pending request.
- Same key returns the same request ID.
- Different key returns 409.
- No duplicate request.
- No other employee data change.
- No unauthorized approval.

Evidence: outputs/live_confirmation_qa.json.

Sequential testing does not establish concurrency safety.

## Monitoring Evidence

- Total historical requests: 28.
- Execution error rate: 0%.
- Historical P95 latency: 31.28s.
- Latency alert triggered.
- Monitoring access restricted to administrators.

Evidence: outputs/monitoring_qa.json.

Historical monitoring includes earlier QA runs.
The isolated evaluation server was stopped before
its monitoring evidence could be collected.

## Release Decision

**GO ? all official release gates passed.**

This is a milestone evaluation release decision,
not unrestricted production approval.

Residual risks include LLM variability, latency,
credential management, policy freshness, unavailable
cost estimates, and untested concurrent transactions.

## Regression Cases Added

- Sensitive-pattern redaction.
- Provider failure and safe abstention.
- Invalid citation rejection.
- Proposal authorization and expiration.
- Request-scoped diagnostics.
- Leave notice reason codes.
- Evidence verifier status.
- Bounded answer repair success and failure.

## Evidence Files

- outputs/evaluation_baseline.json
- outputs/evaluation_report.json
- outputs/detailed_live_qa.json
- outputs/evidence_repair_qa.json
- outputs/live_confirmation_qa.json
- outputs/monitoring_qa.json
