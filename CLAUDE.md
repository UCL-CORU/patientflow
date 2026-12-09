# CLAUDE.md

## Git: no commits without permission

- Never run `git commit`, `git commit --amend`, or stage-and-commit workflows unless the user explicitly asks in the current message.
- Preparing a commit message or showing `git status` / `git diff` is fine; creating the commit is not.
- Do not treat "push", "open a PR", "finish up", or similar as permission to commit.

### Commit messages

Write a short header line, a blank line, then succinct bullets saying what changed and why. Skip the bullets only for trivial changes.

## Docstring conventions (Python files)

Docstrings are numpydoc, rendered by mkdocstrings. Sphinx roles are not rendered and show up as raw text.

### No Sphinx roles

Do not write `:meth:`, `:class:`, `:func:`, `:attr:`, `:mod:` or similar roles. Use plain double backticks.

```text
# BAD
Same rules as :meth:`DirectAdmissionPredictor.predict`.
A :class:`~datetime.date` anchors the calendar day.

# GOOD
Same rules as ``DirectAdmissionPredictor.predict``.
A ``datetime.date`` anchors the calendar day.
```

Do not add new roles. Leave existing ones in untouched code unless asked to clean them up.

### One entry per parameter

Give every parameter its own `name : type, default` entry, even when a subclass inherits it. Do not group several parameters on one line with "As for the parent". When a parent's description is long, write a one-line summary and add "See ``Parent.method``". Say when a parameter is deprecated or ignored.

```text
# BAD
prediction_window, yta_time_interval, num_days, epsilon, y
    As for ``IncomingAdmissionPredictor.fit``.

# GOOD
prediction_window : timedelta, optional
    Deprecated. Pass ``prediction_window`` to ``predict()`` instead.
yta_time_interval : timedelta
    The granularity of arrival-rate buckets. Required.
num_days : int, optional
    Divisor for the pooled arrival rates. See ``IncomingAdmissionPredictor.fit``.
y : None, optional
    Ignored, present for compatibility with scikit-learn's fit method.
```
