# Product audit

## What the repository actually provided

The earlier dashboard centered on a status/metrics overview and exposed separate pages for live inference, routing, analytics, experiments, dataset evaluation, reports, and system information. Several were empty or depended on application records that did not exist yet. “Live inference” was a form around an adapter boundary, not a prompt-to-route implementation. Dataset evaluation had no usable runner. Diagnostics and research controls were too prominent for an ordinary user.

There is valuable existing research functionality: the offline trace replay reads stored traces and recorded outcomes. It is not live inference and should remain labelled as replay. The research implementation and data remain teammate-owned.

## Product decision

Make a chat workspace the default. Keep provider endpoint and connection status in Settings. Place saved application runs and existing evaluation tools behind a collapsed project-tools section in Settings. Preserve offline trace replay. Remove duplicate or empty user-facing destinations. Keep technical execution information collapsed after a real successful response.

## Integration reality

The repository does not expose a complete callable interface that accepts an arbitrary user prompt, chooses the task/router inputs, runs the teammate's policy and selected action, and returns a normalized answer. `robustcompute/routing/router.py` and `baselines.py` are empty. Existing model/action interfaces are task- and dataset-specific. The UI must not guess a route or load Qwen on the laptop.

The current app therefore connects only to a separately supplied orchestration service. Until it advertises a supported `automatic` mode, chat input remains disabled with a Settings link. This is an honest, usable connection state, but it is not yet an end-to-end AI product. The research team must provide the actual orchestration endpoint/factory and own the route decision.

## Model/provider independence

The application contract is model-vendor neutral. The remote service can wrap Qwen, an OpenAI-compatible endpoint, or another provider if that service implements the contract and maps provider capabilities correctly. `OpenAICompatibleProvider` is a building block, not an end-to-end integration: it is not wired into the missing router. “Any AI” compatibility is not claimed.

## Security and audience

The ordinary navigation shows only Chat and Settings. Research pages remain available through links inside Settings, but this is visual organization, not access control. The current app has no authentication or authorization and is suitable only for a trusted local environment. Do not expose it as a multi-user service without adding access controls. API keys are environment-only and not shown in Settings or stored in SQLite.
