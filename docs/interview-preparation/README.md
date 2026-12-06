# RobustCompute Interview Preparation

This guide explains the repository as it exists today. It is written for a beginner preparing to explain both the application contribution and the team's earlier research work.

## Read in this order

1. [Project mastery](01-project-mastery.md) - the purpose, scope, and honest project story.
2. [Architecture](02-architecture.md) - components, boundaries, request flow, and what is not connected.
3. [Source walkthrough](03-source-code-walkthrough.md) - what the important files do.
4. [Research explained](04-research-explained.md) - tasks, actions, routing, datasets, and evaluation.
5. [Technologies](05-technologies.md) - what each dependency is doing here.
6. [Interview questions](06-interview-question-bank.md) - 100 questions with a repeatable answer framework.
7. [Debugging scenarios](07-debugging-scenarios.md) - how to reason through likely failures.
8. [Interview pitches](08-interview-pitches.md) - concise, accurate ways to present the work.
9. [Learning plans](09-learning-plans.md) - seven-day and fourteen-day study schedules.
10. [Quick reference](10-quick-reference.md) - paths, commands, endpoint and status crib sheet.
11. [Ownership and limitations](11-ownership-and-limitations.md) - contribution boundaries and claims to avoid.
12. [Glossary](12-glossary.md) - plain-language definitions.

The printable [complete interview mastery PDF](RobustCompute_Complete_Interview_Mastery.pdf) includes the guide material in one file.

## Accuracy rules

- The Streamlit application, FastAPI endpoints, SQLite persistence, settings and provider boundary are implemented.
- The application can forward requests to a configured remote inference service. No inference service is bundled by default.
- The generic app provider adapter and the research router are not wired together. Live adaptive routing from Chat is not implemented.
- Offline trace replay uses recorded outcomes. It does not run a new model inference or prove live routing works.
- Research metrics are dataset- and experiment-specific. Do not present a validation or oracle result as a production guarantee.
- Check source paths and this repository's README/docs before repeating a claim; branch contents can change.

## Prerequisites

Know basic Python, functions, classes, HTTP, JSON, SQL, Git, and the idea of a train/test split. You do not need to know every research equation before starting. The guide builds from the user-visible behavior inward.
