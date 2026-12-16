"""Small Bernoulli Naive Bayes risk model trained on explicitly synthetic history."""
import argparse
import json
import math
from pathlib import Path
from xml.etree import ElementTree
from scripts.prioritize import changed_files

HISTORY = Path('.ci/history.json')
# Features: app changed, config changed, broad change, tests failed, recent real deployment failure.
TRAIN = [
 ((0,0,0,0,0),0), ((1,0,0,0,0),0), ((1,0,1,0,0),0),
 ((0,1,0,0,0),0), ((1,1,1,0,0),0), ((0,0,0,0,1),0),
 ((1,1,1,1,0),1), ((1,0,0,1,0),1), ((0,1,1,0,1),1),
 ((1,1,0,0,1),1), ((0,0,0,1,0),1), ((1,1,1,0,1),1),
 ((0,1,0,1,1),1), ((1,0,1,1,1),1),
]
NAMES = ('app_changed', 'configuration_changed', 'broad_change', 'tests_failed', 'recent_deployment_failure')


def read_history(path=HISTORY):
    return json.loads(path.read_text()) if path.exists() else []


def record_history(release, outcome, demo=False, path=HISTORY):
    history = read_history(path)
    history.append({'release': release, 'outcome': outcome, 'demo': demo})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(history[-50:], indent=2))


def read_tests(path):
    root = ElementTree.parse(path).getroot()
    suites = [root] if root.tag == 'testsuite' else root.findall('.//testsuite')
    result = {k: sum(int(s.get(k, '0')) for s in suites) for k in ('tests','failures','errors','skipped')}
    if result['tests'] == 0:
        raise ValueError('No test results; run pytest first')
    return result


def probability(x):
    scores = []
    for c in (0,1):
        examples = [v for v, y in TRAIN if y == c]
        logp = math.log(len(examples) / len(TRAIN))
        for i, value in enumerate(x):
            p = (sum(v[i] for v in examples) + 1) / (len(examples) + 2)
            logp += math.log(p if value else 1-p)
        scores.append(logp)
    return 1 / (1 + math.exp(scores[0]-scores[1]))


def assess(paths, tests, history):
    real = [r for r in history if not r.get('demo')][-5:]
    failed = bool(tests['failures'] + tests['errors'])
    x = [int(any(p.startswith('app/') for p in paths)),
         int(any(p.startswith(('.github/', 'scripts/')) or p in ('Dockerfile','requirements-dev.txt') for p in paths)),
         int(len(paths) >= 5), int(failed),
         int(any(r['outcome'] != 'success' for r in real))]
    p = probability(x)
    return {'model': 'Bernoulli Naive Bayes; synthetic training data', 'risk_score': round(p, 4),
            'risk_level': 'HIGH' if p >= .65 else ('MEDIUM' if p >= .35 else 'LOW'),
            'features': dict(zip(NAMES, x)), 'changed_files': paths, 'test_results': tests,
            'recent_real_deployments': real, 'demo_failures_excluded': sum(bool(r.get('demo')) and r['outcome'] != 'success' for r in history),
            'recommendation': 'BLOCK: tests failed' if failed else ('Extra review before production; staging allowed with health gates' if p >= .65 else 'Proceed to staging with health gates')}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--junit', default='artifacts/junit.xml')
    parser.add_argument('--changed', default=None)
    parser.add_argument('--output', default='artifacts/risk.json')
    args = parser.parse_args()
    paths = args.changed.split(',') if args.changed is not None else changed_files()
    report = assess(paths, read_tests(args.junit), read_history())
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 1 if report['recommendation'].startswith('BLOCK') else 0

if __name__ == '__main__':
    raise SystemExit(main())
