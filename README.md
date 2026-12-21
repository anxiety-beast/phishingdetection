# Phishing Website Detection Using Reinforcement Learning
## SCD Lab Assignment 2 — Tasks 1, 2 and 3 only

This self-contained module demonstrates the CI/CD requirements on a sample RL phishing detector. It is not a replacement for your trained project model. It uses a small synthetic dataset and a one-step Q-learning policy. The API never fetches submitted URLs. No cloud account, API key or real phishing sites are required. Python 3.10+ (3.12 in CI), Git, and Docker Engine or Docker Desktop running Linux containers are required for staging. The API and testing require Python only. GitHub Actions provides ephemeral staging on its hosted runner, not a persistent public deployment.

## Ubuntu quick start

From the repository root, use Python 3.10 or newer with venv support.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m compileall -q app scripts
python -m pytest -q --junitxml=artifacts/junit.xml
python -m scripts.risk
python -m app.server
```

In another terminal, check the running demo. Stop the server with Ctrl+C.

```bash
curl -sS http://127.0.0.1:8000/health
curl -sS -H 'Content-Type: application/json' -d '{"url":"https://example.org"}' http://127.0.0.1:8000/predict
curl -sS -H 'Content-Type: application/json' -d '{"url":"https://verify.example.test"}' http://127.0.0.1:8000/predict
curl -sS http://127.0.0.1:8000/metrics
```

The two examples should return `legitimate` and `phishing` respectively. The staging checks require both the label and action to agree for each example. A restored release must also pass both checks before rollback is reported as verified.

The demo accepts UTF-8 JSON with a single Content-Length and a body of up to 8,192 bytes. The URL limit is 2,048 characters. Invalid input returns 400, oversize bodies return 413, and unsupported media types return 415. Use reserved examples for testing.

`/metrics` includes uptime and per-process counts for legitimate, phishing and rejected prediction requests. Counts include smoke tests and reset on restart. The Python server suppresses request-line logs. Check proxy logging separately before using any sensitive data.

## Task 1 (5 marks): architecture
1. Open `docs/architecture.png` and `docs/deployment.png`. The first shows GitHub → build → prioritized PyTest → AI risk assessment → Docker staging → health checks/rollback → evidence. AI-assisted test creation is documented in `docs/AI_TESTING.md`.
2. Explain how integration errors are detected automatically, previous failures and changed dependencies run first, and deployment is stopped on failed tests. `/health` and `/metrics` provide basic monitoring. CPU/memory anomaly detection and scaling are shown as a proposed production extension only (not implemented by Tasks 2–3). `docker stats --no-stream` can show actual container CPU/memory locally.

## Task 2 (5 marks): build and test
Extract the ZIP, open the folder containing `app` in VS Code, and use PowerShell:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m compileall -q app scripts
.\.venv\Scripts\python.exe -m pytest -v -s --junitxml=artifacts/junit.xml
.\.venv\Scripts\python.exe -m pytest -v -s --changed app/detector.py --junitxml=artifacts/junit.xml
.\.venv\Scripts\python.exe -m scripts.risk --changed app/detector.py,Dockerfile
```

The first test run uses real Git changes if available; `--changed` explicitly demonstrates dependency ordering even before a Git repo exists. For prior-failure demonstration, a real failed test is cached automatically. To reproduce safely: append a temporary `def test_demo_failure(): assert False` to `tests/test_detector.py`, run pytest, then change only `False` to `True` and rerun. The previously failing test should receive score 100 or higher and run first. Remove the temporary function and rerun before pushing. The risk command returns nonzero if JUnit contains failures.

Optional manual API check: run `.\.venv\Scripts\python.exe -m app.server` in one terminal; in another run:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict -ContentType 'application/json' -Body '{"url":"https://verify.example.test"}'
```

Stop server with Ctrl+C. Expected sample prediction: phishing. A legitimate sample is `https://example.org`. These are demonstration predictions only.

## Task 3 (5 marks): Docker, automated staging, risk, rollback
Start Docker Desktop and verify `docker info`. Run commands in the project root:

```powershell
docker build -t phishing-rl:lab .
.\.venv\Scripts\python.exe -m scripts.deploy deploy --image phishing-rl:lab --release stable
.\.venv\Scripts\python.exe -m scripts.deploy deploy --image phishing-rl:lab --release candidate
.\.venv\Scripts\python.exe -m scripts.deploy status --expect candidate
Invoke-RestMethod http://127.0.0.1:8080/health
.\.venv\Scripts\python.exe -m scripts.deploy deploy --image phishing-rl:lab --release faulty --fail-after-switch
$LASTEXITCODE
.\.venv\Scripts\python.exe -m scripts.deploy status --expect candidate
Invoke-RestMethod http://127.0.0.1:8080/health
docker ps
docker stats --no-stream
```

The gateway waits for Nginx to write its process ID before validating and reloading the route. If the process ID stays unavailable, staging fails and the deployment script attempts to restore the previous release.

Expected: stable starts blue, candidate switches to green, faulty starts blue then is intentionally stopped after gateway traffic has switched. Real HTTP health check fails, gateway switches back to green, and health and prediction smoke checks verify candidate. Exit 2 is intentional and means rollback verified. Exit 3 means rollback failed; do not treat it as success. Use `--broken` in place of `--fail-after-switch` for an optional preflight failure demonstration; the previous route never changes. One fixed gateway endpoint plus two slots allows a fast route reversal without rebuilding the old image. These demonstrations reuse one image with distinct release IDs; they verify mechanics, not differences between model versions.

### Run the actual GitHub Actions workflow (required for automated CI/CD)
The workflow runs on pushes and pull requests. To run it manually, open **Actions**, select **Phishing RL AI-assisted CI-CD** and choose **Run workflow** on the desired branch.

Open repository → Actions → Phishing RL AI-assisted CI-CD → latest run. It installs dependencies, compiles source, runs prioritized tests, scores deployment risk, builds the Docker image, deploys two releases on the hosted runner, injects a failed third release, verifies rollback and uploads `lab-evidence`. Pull requests run build/tests/risk but do not deploy. History is cached across branch runs where cache is available. A fresh runner has no persistent previous container; the workflow creates a stable release within each run. Docker image downloads require internet. Staging is isolated and cleaned up afterwards.

### Screenshots for submission
- Task 1: `docs/architecture.png`.
- Task 2: successful GitHub Actions build, test summary, priority output, AI-generated test file, risk JSON. For AI test proof see `docs/AI_TESTING.md`.
- Task 3: `docs/deployment.png`, Docker build, successful `/health`, switched release, `ROLLBACK VERIFIED` and final health showing previous release, GitHub Actions deployment job and `lab-evidence` artifact.

Cleanup after taking screenshots:

```powershell
.\.venv\Scripts\python.exe -m scripts.deploy cleanup
```

## Validation and limitations
Run `python -m pytest -q` to exercise the HTTP server and the deployment logic. Local tests simulate Docker operations, including delayed gateway startup. The push workflow runs Docker and Nginx on a temporary Ubuntu runner. To confirm recovery, look for `ROLLBACK VERIFIED` and `Rollback demo passed` in that run’s deployment log. The earlier local run in `docs/validation.txt` records the original baseline only.

The deployment risk score uses synthetic history. The detector also uses synthetic training examples. Neither the test count nor a successful rollback measures accuracy on real-world URLs.
