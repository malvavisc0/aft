# Coding Standard

Canonical code-quality standard for `aft`. Workflow, commands, and process
live in `AGENTS.md`; this document governs what code is allowed to exist.
Binding for all code in `src/aft`, `tests/`, and `scripts/`.

Sources: PEP 8, PEP 20, Google Python Style Guide, *Clean Code* (Martin),
[error-handling anti-patterns](https://github.com/charlax/antipatterns/blob/master/error-handling-antipatterns.md),
[anti-defensive programming](https://www.skillsdirectory.com/skills/archibate-anti-defensive),
[vulture](https://github.com/jendrikseipp/vulture) dead-code practice.

## Philosophy

1. **Readable over clever.** Code is read far more than written. A reader
   must understand intent without reverse-engineering logic.
2. **Minimal.** Every line is a liability. If a line can be deleted without
   losing behavior, delete it.
3. **Fail fast, fail loud.** Internal errors crash immediately and visibly.
   Problems get fixed, not hidden. Systems that fail fast have fewer
   outages because they are honest about what can go wrong.
4. **Explicit over implicit.** No magic defaults, no silent coercion, no
   hidden state. If behavior matters, it appears in the code.
5. **Trust contracts internally.** Validate at system boundaries (CLI,
   file/network I/O, external APIs, user input). Internal code trusts its
   contracts and crashes on violations.

## Structure

- Functions are small and do one thing. One level of abstraction per
  function. Few parameters (≤ 3; beyond that, group into a dataclass).
- Modules have one responsibility. Split by responsibility, never merge
  concerns to stay under a limit.
- File size: no file exceeds 600 lines; hard cap 660. Split first when
  approaching the limit.
- No mutable module-level globals. No clever tricks.

## Naming

- PEP 8: `snake_case` functions/variables/modules, `CapWords` classes,
  `UPPER_CASE` constants.
- Names reveal intent. No abbreviations, no disinformation, no cute names.
  If a name needs a comment, rename it.
- Consistency: same concept → same name everywhere.

## Types

- Type hints always — signatures, returns, and non-trivial locals.
- `basedpyright` (standard) must pass clean. No `type: ignore` comments.
- No implicit `Any`. If a type can't be expressed, fix the design, not the
  checker.

## Error Handling

Banned:

| Pattern | Instead |
|---|---|
| `except:` / `except Exception: pass` | Let it crash, or catch specific and handle |
| Swallow-and-continue (`logger.warning` + `continue`) | `raise` — warnings are ignored |
| Catch-re-raise chains (`except X: raise Y()`) per layer | Handle once, at the outermost layer with context |
| Catch-all conversion (`except: raise ValueError(...)`) | Catch specific exceptions; `raise ... from e` |
| Sentinel returns for failure (`return None`/`-1`/`""`) | Raise; a valid-looking result for a failed operation is a hidden bug |
| Unrelated exception types (`RuntimeError` for a type problem) | Semantically correct type (`TypeError`, `KeyError`, …) |

Rules:

- Catch only what you can handle. Handling = recover meaningfully, or
  translate with full context at a boundary. Otherwise don't catch.
- Error recovery belongs at the outer layers (end-to-end principle).
  Internal layers propagate.
- Graceful degradation happens at the top level with an explicit user-facing
  message and logging — never by silencing exceptions deep inside.

## No Fallbacks

Defensive code that fabricates answers is worse than a crash. Banned:

| Pattern | Instead |
|---|---|
| `d.get("required_field", default)` | `d["required_field"]` |
| `x or fake_value` (null coalescing to fabricate) | Explicit `if x is None:` logic |
| `int(d.get("x", 0))` (coercion masking type bugs) | Let type errors surface |
| `try: new_api() except AttributeError: old_api()` (compat shims) | Migrate; delete the old path |
| Null checks on values the contract guarantees non-null | Trust the contract |
| Re-validating caller-guaranteed input in internal functions | Validate once, at the boundary |
| Fabricated defaults (`datetime.now()` for missing `created_at`) | Require presence |
| Dead fallback branches "just in case" | Delete — write the branch when the case exists |

Defensive handling *is* correct only at system boundaries: external input
validation, user-facing error messages, transient I/O failures (timeouts,
rate limits), public library entry points.

## No Dead Code — Zero Tolerance

Dead code is unused code. It misleads readers and rots silently. Banned:

- Unused imports, variables, parameters, functions, classes, methods.
- Unreachable code; commented-out code; stale feature flags.
- Unused dependencies in `pyproject.toml`.
- Tests that always pass or restate the implementation.
- Speculative code: defensive branches, abstractions, or options for
  futures that may never come.

Removal is the fix — never `# noqa`, never "keep for later". If it's needed
again, git remembers.

## Comments & Docstrings

- Docstrings for public APIs. Nothing else needs one unless the *why* is
  non-obvious.
- No narrative comments ("# increment counter"), no commented-out code,
  no comment trails of past decisions. Git is the history.
- Comments explain *why*, never *what*.

## Dependencies

- Prefer the standard library.
- Don't invent APIs: verify any third-party API against installed source or
  stubs before use.
- Every dependency must earn its place; audit and remove unused ones.

## Tests

- Pin behavior that can regress — not implementation details, not
  trivialities.
- A few real-behavior tests beat a thick suite that pins nothing.
- Reproduce bugs minimally before fixing.

## Enforcement

Gates that must pass on every change (`AGENTS.md` workflow):

| Gate | Command | Catches |
|---|---|---|
| Lint | `uv run ruff check .` | unused imports/vars (F), blind excepts (BLE), unused args (ARG), commented-out code (ERA), bugbear (B), simplify (SIM), style (E/W/I) |
| Format | `uv run ruff format .` | formatting |
| Types | `uv run basedpyright` | type errors, implicit `Any` |
| Complexity | `uvx radon cc src/aft -nc` | functions ≥ grade C |
| Dead code | `uvx vulture src/aft` | unused functions/classes/vars |
| Tests | `uv run pytest` | regressions |

`# noqa` is banned except where a broad catch is the deliberate contract at
a trust boundary (probing arbitrary generated code, self-test harnesses);
each use needs a one-line justification.

Review checklist — reject code with:

1. Swallowed exceptions or sentinel fallback returns.
2. Fabricated defaults / `.get(..., default)` on required fields.
3. Any dead, unused, commented-out, or speculative code.
4. Missing type hints or `type: ignore`.
5. Functions that do more than one thing, or files near the size cap.
6. Comments that narrate what the code already says.
