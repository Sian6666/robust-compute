# 8. Interview Pitches

## 30-second version

“RobustCompute explores how an AI system can trade answer quality against inference cost. The repository combines a research track with a small application track. I built the Streamlit workspace, FastAPI integration layer, persistence, provider boundary, and Windows setup. Offline trace replay and research artifacts are present, but the app is not yet wired to a live adaptive router, so I describe that as the next integration step rather than a shipped feature.”

## 90-second version

“The project studies whether to stop after an initial answer, spend more tokens on reasoning, or retrieve context for a question. More work can increase quality but costs time and resources. The research side records traces and trains/evaluates action-gain models on GSM8K and HotpotQA. I worked on making the project usable: primary Chat and Settings pages, a FastAPI API, local SQLite conversation and run persistence, a remote inference contract, a provider adapter building block, and Windows scripts. The chat service validates input, checks service status/capabilities, forwards the request, validates the response, and records failure or success. One important limitation is that the research router and provider boundary are not connected to chat. There is no bundled inference service, auth, or multi-user production database. That separation helped me keep claims accurate and makes the remaining integration explicit.”

## Deep-dive structure

1. **Problem:** variable inference effort can trade quality for latency/resource cost.
2. **User path:** Chat checks readiness, service forwards, response or failure is persisted.
3. **Design:** UI -> use case -> adapter -> remote inference service; SQLite stores local records.
4. **Research:** base result + pre-decision state -> choose STOP/REASON/RETRIEVE in offline experiments.
5. **Ownership:** distinguish application/backend contribution from teammate research/ML work.
6. **Limitations:** live router integration, authentication, provider coverage, and multi-user serving.
7. **Next step:** define a stable typed router service contract, integrate one action path end-to-end, add contract tests, then expand providers.

## Tell me about a design decision

“I used an application-facing adapter so the Streamlit and service flow need not know transport details. The interface makes the integration seam testable with fake adapters. It does not make all models compatible automatically: the remote service still has to meet the status and inference contracts, and each provider needs explicit capability and error handling.”

## Tell me about a failure

“A readiness check can pass while the inference request still fails, because status is a snapshot. I would inspect request ID, adapter URL/auth/timeout, upstream status, response schema, and persistence separately. The service maps unavailable, unsupported, gateway, and timeout failures into distinct outcomes; I would test each with a fake adapter so the UI never substitutes a fabricated answer.”

## Tell me about testing

“Application tests use temporary SQLite and fake inference adapters, so they can verify validation, persistence, mode handling, and error paths without downloading a model. Research tests have heavier dataset/model requirements. Passing app tests does not establish model quality or prove a live router works.”

## Tell me about team contribution

“I own the application and backend integration work. My teammate owns the original ML/research path, including data and routing experiments. I preserve that boundary in code organization and documentation; I do not present the research results as my own.”

## Strong follow-up questions to ask

- What operational cost should the router optimize: latency, money, energy, or a weighted combination?
- Which provider capabilities are required for the first live integration?
- Should inference run synchronously, in a background job, or through a queue?
- What authentication and deployment boundary should protect prompts and credentials?
- Which held-out evaluation and baseline would justify enabling a route?

## If you do not know an answer

Say what you verified, name the file or experiment that would answer it, and separate fact from hypothesis. For example: “I know the app requires the service to advertise `automatic`; I would inspect the upstream status payload and contract test to find why it is missing.”
