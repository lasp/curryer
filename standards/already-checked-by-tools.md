# Already checked by tools

Requests from past reviews that a configured linter or hook already enforces, so no rule repeats them.

- Old-style `Union[...]` and `Optional[...]` annotations: ruff `UP007` and `UP045` (pr-0089).
- Import order: ruff `I001`. Module-level imports below other code: ruff `E402` (pr-0070, pr-0133).
- Spelling: codespell, in pre-commit.
