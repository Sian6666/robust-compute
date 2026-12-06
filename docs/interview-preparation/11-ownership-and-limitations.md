# 11. Ownership and Limitations

## Contribution boundary

### Application and software engineering contribution

The app/backend track includes Streamlit navigation and pages, chat and settings flows, the application service, FastAPI endpoints, remote inference contract, OpenAI-compatible provider building block, local persistence, experiment records and exports, application tests, Windows launch scripts, and product/architecture documentation. See repository contribution notes and Git history for attribution.

### Teammate's research and ML contribution

The research track includes the original model and action work, data collection and processing, traces, telemetry experiments, router training/evaluation scripts, model/result artifacts, and research interpretation. The application layer wraps and preserves that work but does not claim its authorship.

The boundary is a project governance fact, not a judgment about relative value. Describe your actual commits and files if asked.

## Current limitations

1. No live path currently turns arbitrary Chat prompts into research `Task`, runs BASE, builds router state, selects actions, and normalizes the result.
2. Application provider adapter is not connected to the research model/router.
3. Only explicitly implemented provider/service contracts can work; “any AI” support is not automatic.
4. No inference service is bundled/configured by default; chat remains disabled without a capable service.
5. No authentication, role-based access, tenant isolation, or CSRF/security deployment layer is implemented.
6. SQLite is suitable for local single-user development, not concurrent production workloads.
7. Local research model loading is resource intensive and depends on model weights, PyTorch and hardware compatibility.
8. Dataset and action support is scoped: `BaseInference` is GSM8K; Hotpot actions are HotpotQA; retrieval requires supplied context.
9. Research traces and measured metrics are limited to collected tasks and hardware. Cost proxies and predicted gains are experimental.
10. A quality oracle uses outcomes known after the decision; it is not deployable.
11. Trace replay analyzes existing rows and is not live inference.
12. Collapsed navigation reduces distraction but is not privacy/access control.

## Sensible next steps

1. Agree on a versioned router-service contract with research owners.
2. Implement one end-to-end action for one supported task with typed input/output and no implicit fallback.
3. Add contract tests covering readiness, timeout, invalid output, and an unsupported dataset.
4. Benchmark held-out quality and resource cost against fixed-action baselines.
5. Add auth/secrets controls and a server database only when deployment needs them.
6. Add another provider only with explicit capability mapping, timeout/error semantics, and tests.

## Be precise in an interview

Say **implemented** for code that is present and wired. Say **available as an adapter/contract** for a seam that requires an external service. Say **offline experiment/replay** for stored traces and trained artifacts. Say **planned** only for future work. Do not blur those categories to make the system sound more complete.
