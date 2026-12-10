# Contributing

Thanks for helping with `sports`. Bug reports and feature ideas go to the [issues](https://github.com/roboflow/sports/issues); code and docs come in as pull requests. Participation is covered by the [code of conduct](CODE_OF_CONDUCT.md). Report vulnerabilities privately, as described in the [security policy](SECURITY.md).

## Setup

You need Python 3.11 or newer and [uv](https://docs.astral.sh/uv/). Fork the repository, clone your fork and run from its root:

```bash
uv venv --python 3.12
uv pip install -e . --group test
```

## Tests

```bash
uv run --no-sync pytest
```

Add tests for behavior you change. Tests must run without model weights, network downloads or a GPU.

## Lint and format

```bash
uvx pre-commit run --all-files
```

Some hooks rewrite files; review the changes and run again.

## Pull requests

- Keep one topic per pull request.
- Write the commit subject as `type(scope): detail` or `type: detail`, 50 characters or fewer.
- Say what you ran to check the change.
- Do not commit model weights, videos or API keys.

## Demos

Demos live under `examples/`, outside the installed package, and their tests under `examples/_tests/`. Code that more than one demo can reuse belongs in `sports/`. See the [soccer demo](../examples/soccer/README.md) for how a demo documents its setup and modes.

The repository layout is described in [AGENTS.md](../AGENTS.md).
