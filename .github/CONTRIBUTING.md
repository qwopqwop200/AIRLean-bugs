# Contributing to AIRLean-bugs

This repository accompanies [AIRLean](https://github.com/qwopqwop200/AIRLean) and follows [AIRLean's contributing guidelines](https://github.com/qwopqwop200/AIRLean/blob/main/.github/CONTRIBUTING.md).

## Public bugs only

- **Never commit or mention an unreleased upstream bug.** A bug belongs in this repository only after it is public upstream (see [AIRLean `.github/CONTRIBUTING.md#publishing-a-bug`](https://github.com/qwopqwop200/AIRLean/blob/main/.github/CONTRIBUTING.md#publishing-a-bug) and [`.github/SECURITY.md`](SECURITY.md)).
- Never commit raw AIRLean recordings, machine-local paths, or credentials.

## Repro contract

Every `*/repro.py` must import [`repro_contract.py`](../repro_contract.py) before any non-stdlib imports, with a guarded `ImportError` handler that exits `2`:

```python
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
try:
    from repro_contract import cannot_run, need, reproduced
except ImportError as e:   # not run from an AIRLean-bugs checkout: exit 2, never 1
    print(f"CANNOT RUN: {e}", flush=True)
    sys.exit(2)
```

Exit codes: `1` = reproduced, `0` = not reproduced, `2` = cannot run.

## Pull requests

Open a pull request against `main` with an updated entry in [`README.md`](../README.md). CI (`.github/workflows/ci.yml`) checks:
- `repro_contract` guard in every `*/repro.py`
- `AIRLEAN_REPRO_DRY=1` dry-run exit code `2` for every `*/repro.py`
- `python3 -m py_compile` across all `.py` files
- local-path and secret scan
- relative markdown links across all `.md` files
