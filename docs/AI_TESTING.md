# Task 2 — AI-assisted testing evidence

Assistant: ChatGPT. Prompt used as the design brief: Generate additional PyTest cases for the URL detector and HTTP API, especially invalid URLs, length boundaries, IPv6, user information, malformed JSON payloads, and Q-learning state coverage. Prioritize tests by changed source, dependencies and prior failures; retain the complete regression suite.

- Original tests: `tests/test_detector.py`, `tests/test_api.py`.
- Additional AI-generated tests: `tests/test_ai_generated.py` (20 parametrized cases). Validate against the documented input contract, not against another AI answer.
- The initial suite found a real defect: the highest-risk Q-learning state had no training example. Added two synthetic examples covering multiple features. The risk model blocked the initial failed run. The corrected suite passes.
- `conftest.py` and `scripts/prioritize.py`: score = 100 for previous failure + 40 for direct test change + 20 for changed dependency. All regression tests run, but earlier feedback on affected or previously failing cases is possible. This does not establish a shorter total test time.
- `scripts/risk.py`: AI model (Bernoulli Naive Bayes) scores changed paths, configuration changes, change count, JUnit failures and the last five real deployment outcomes. The model is trained on illustrative synthetic examples, not calibrated production data. A failed test always blocks deployment independently of model output. High model risk recommends review before production; staging remains guarded by actual health and smoke checks. Injected demo failures are logged but excluded from real-failure features.
- Test data is fictional/reserved, no external URLs are visited. The sample Q-learning detector is a one-step contextual RL demonstration, not a validated phishing classifier.
