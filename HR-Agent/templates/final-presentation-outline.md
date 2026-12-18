# Final Presentation Outline

## 1. User problem and measurable success criteria

Manual HR inquiries, reliable policy answers,
identity-bound data access, and safe leave actions.

## 2. Why RAG + bounded agent

Frequently changing policies, factual grounding,
structured tools, and limited agent execution.

## 3. Architecture and trust boundaries

Streamlit, FastAPI, authorization, LLM, tools,
Neon, retrieval, Redis, confirmation, and telemetry.

## 4. Retrieval and citation design

Seven policy documents, 15 chunks, 1536 dimensions,
lexical search, semantic search, RRF, reranking,
citation validation, and evidence verification.

## 5. Tool and confirmation design

Four declared tool schemas, own balance,
validated proposal, explicit confirmation,
pending-only status, and idempotency.

## 6. FastAPI and deployment

Local FastAPI and Streamlit.
Neon PostgreSQL and live model API.
No Docker following instructor guidance.

## 7. Evaluation results and failure analysis

Initial: 86.67%, NO-GO.
Final: 100%, GO.
Explain troubleshooting, fixes, and retests.

## 8. Monitoring evidence

28 historical traces, 0% recorded execution errors,
P95 latency alert, and admin-only access.

## 9. Governance controls and residual risks

Privacy, authentication, human confirmation,
LLM variability, policy freshness, latency, and cost.

## 10. Demo, limitations, and next steps

Insert instructor-provided cases once available.

For each case show expected answer, actual answer,
citation, tool execution, trace, and QA result.

For failed cases show evidence-backed root cause,
resolution, and regression results.
