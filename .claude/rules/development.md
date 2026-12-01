# Development Workflow

## Test-Driven Development (TDD)

Follow RED → GREEN → REFACTOR workflow:

1. **RED**: Write a failing test that defines desired behavior
2. **GREEN**: Implement minimal code to make the test pass
3. **REFACTOR**: Improve code quality while keeping tests green

## Package Management

- Change dependencies in `pyproject.toml` through `uv`; never edit `requirements.txt` or
  `uv.lock` by hand

## Commit Conventions

Use conventional commits for clear history and release automation:

- `feat:` — New features (minor version bump)
- `fix:` — Bug fixes (patch version bump)
- `feat!:` or `BREAKING CHANGE:` — Breaking changes (major version bump)
- `chore:`, `docs:`, `style:`, `refactor:` — No version bump
- All commits should be atomic and pass tests

## Code Quality

- Prefer functional composition over class hierarchies
- Keep functions small and focused on a single responsibility
- Use pure functions without side effects when possible
- Data structures and functions over objects with methods
- YAGNI: Implement only what's immediately necessary
- DRY: Extract common logic, but avoid premature abstraction

## Error Handling

- Validate inputs early and fail immediately on invalid data
- Use "fail fast" principle — surface failures immediately
- Log errors comprehensively before failing
- Propagate errors up the stack to the appropriate handler

## Debugging

- Do not assume root cause without evidence
- Verify hypotheses against logs, timestamps, and context
- If diagnosis is corrected, fully re-investigate rather than patching
- Use systematic debugging approaches

For a native crash on macOS (exit 139/133), use the `macos-crash-investigation` skill.

## Security

- Never commit API tokens or secrets
- Use environment variables for configuration
- Validate at system boundaries (user input, external APIs)
- Avoid command injection, XSS, SQL injection risks
