# Contributing

## Workflow

1. Create a focused branch from `main` for a single logical change.
2. Keep business logic inside domain services rather than FastAPI route handlers.
3. Add or update unit, integration, or security tests covering positive, negative, and adversarial paths.
4. Ensure all local checks pass before opening a pull request:
   * Backend: `ruff check .`, `ruff format --check .`, `mypy`, `pytest`
   * Frontend: `npm run typecheck`, `npm test`, `npm run build`
5. Keep all repository documentation, comments, and commit messages in clear, neutral English describing the system as implemented.

## Commit Message Convention

Use [Conventional Commits](https://www.conventionalcommits.org/):

```text
<type>(<scope>): <imperative summary>

<optional body explaining why the change was made>
```

Common types: `feat`, `fix`, `refactor`, `test`, `docs`, `chore`, `perf`, `ci`.

## Security Disclosures

Never commit API keys, credentials, or real customer documents. When adding new tools, upload handlers, or database tables, update `docs/SECURITY.md` with any resulting trust-boundary or threat-model changes.