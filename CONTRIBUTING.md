# Contributing

Thanks for contributing to `peaked_circuit_sim`.

## Development setup

Install the package in editable mode with the development and benchmarking
extras (a virtual environment is recommended):

```bash
pip install -e .[dev,bench]
```

Optionally install the git hooks so formatting and linting run automatically:

```bash
pre-commit install
```

## Checks

Run all of the following before opening a pull request:

```bash
pytest                          # run the test suite
ruff check .                    # lint
ruff format .                   # format (use --check in CI)
mypy peaked_circuit_sim         # type-check
```

The test suite must pass with no failing **or skipped** tests; CI enforces
this.

## Commits and pull requests

- Use [Conventional Commits](https://www.conventionalcommits.org/) for commit
  messages (e.g. `feat:`, `fix:`, `docs:`, `refactor:`, `test:`, `chore:`).
- Keep changes focused; add or update tests in the same change as the code they
  cover.
- Update `CHANGELOG.md` under the `[Unreleased]` section in **every** pull
  request. CI fails a PR that does not touch `CHANGELOG.md` (unless the
  `no-changelog` label is applied).
- Fill out the pull request template, including the testing checklist.
