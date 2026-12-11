# Initial runtime dependency advisory scan — 2026-12-11

| Scope | Tool | Observed outcome |
|---|---|---|
| Pinned serving dependencies in requirements.lock.txt | pip-audit 2.10.1 | No known vulnerabilities returned |
| Production npm dependencies in package-lock.json | npm audit --omit=dev | 0 advisory matches |

Re-run from the repository:
```bash
python -m pip install -r requirements-dev.txt
python -m pip_audit -r requirements.lock.txt --no-deps
npm audit --omit=dev --audit-level=high
```

This is a point-in-time vulnerability-database check, not a full security audit
or proof of absence of vulnerabilities. OS packages, browser, GPU driver,
infrastructure, custom code and future advisories require separate review.
