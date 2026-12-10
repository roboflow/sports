# Contributing

Thanks for helping with `sports`, a Python package of reusable computer vision tools for sports analytics, plus a soccer demo that uses it. Bug reports and feature ideas go to the [issues](https://github.com/roboflow/sports/issues); code and docs come in as pull requests. Participation is covered by the [code of conduct](CODE_OF_CONDUCT.md). Report vulnerabilities privately, as described in the [security policy](SECURITY.md).

## Layout

| Path                      | Content                                                          |
| :------------------------ | :--------------------------------------------------------------- |
| `sports/annotators/`      | drawing helpers, such as the soccer pitch                        |
| `sports/common/`          | ball tracking (`ball.py`), view transform (`view.py`), `team.py` |
| `sports/configs/`         | pitch dimensions and keypoint layout                             |
| `tests/unit/`             | unit tests for the package, mirrors `sports/`                    |
| `examples/soccer/`        | demo CLI (`main.py`), asset download script, training notebooks  |
| `examples/_tests/`        | tests for the example code                                       |
| `pyproject.toml`          | dependencies and configuration for ruff, codespell and pytest    |
| `.pre-commit-config.yaml` | pinned lint and format hooks                                     |

Only `sports*` is packaged. `examples/` is not part of the wheel.

## Setup

You need Python 3.11 or newer and [uv](https://docs.astral.sh/uv/). Fork the repository, clone your fork and run from its root:

```bash
uv venv --python 3.12
uv pip install -e . --group test
```

Name a regular interpreter with `--python`. A free-threaded build, which `uv venv` may pick by default, can stall the install.

## Tests

```bash
uv run --no-sync pytest                                  # everything
uv run --no-sync pytest tests/unit/common/test_view.py   # one file
```

Keep `--no-sync`: the repository has no `uv.lock`, and the environment is built with `uv pip`.

Add tests for behavior you change. Tests must run without model weights, network downloads or a GPU. CI runs `tests/` and `examples/` as separate jobs on Linux with Python 3.11 to 3.14.

## Lint and format

```bash
uvx pre-commit run --all-files
uvx pre-commit run ruff-check --files sports/common/view.py   # one hook, one file
```

Run linters through pre-commit only, never as bare `ruff` or `mdformat`, so that versions match the pinned hooks. Some hooks rewrite files; review the changes and run again.

Markdown is not hard-wrapped: one line per paragraph.

## Pull requests

- Keep one topic per pull request.
- Write the commit subject as `type(scope): detail` or `type: detail`, 50 characters or fewer.
- Say what you ran to check the change.
- Do not pin exact dependency versions in `pyproject.toml`.
- Do not commit model weights, videos or API keys.

## Demos

Demos live under `examples/`, outside the installed package, and their tests under `examples/_tests/`. Code that more than one demo can reuse belongs in `sports/`. See the [soccer demo](../examples/soccer/README.md) for how a demo documents its setup and modes.

### Soccer demo

The demo needs extra packages on top of the setup above.

```bash
uv pip install -r examples/soccer/requirements.txt
uv run --no-sync python examples/soccer/main.py --help
```

Running a mode also needs the model weights and sample videos that `examples/soccer/setup.sh` downloads from Google Drive into `examples/soccer/data/`. The modes and their full commands are in [examples/soccer/README.md](../examples/soccer/README.md).
