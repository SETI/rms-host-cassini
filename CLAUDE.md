# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

`rms-host-cassini` is the Cassini host plug-in for `oops` (rms-oops). It implements the
`oops.Host` / `oops.host` API for the Cassini instruments, as one of the mission hosts
that live outside rms-oops (see the sibling `rms-host-galileo`). ISS, VIMS and UVIS each
have both `from_file()` and `from_index()`.

## Standards

Tooling and conventions follow **rms-polymath**. `.claude/rules/*.md`, which were copied from
it, are the authoritative coding, testing, documentation, dependency and environment
standards. The repo layout, CI and scripts come from `rms-devenv/repo_template`, adapted as
rms-polymath adapted them. Model changes to packaging, CI or scripts on rms-polymath's
`pyproject.toml`, `.flake8`, `.github/workflows/` and `scripts/`. The rules' references to
the two published `.pyi` stubs and `stubtest` apply here to the stubs described below.

- Hand-aligned columns (assignments, dict colons, `from x     import`) are deliberate. Never
  run `ruff format` or any other auto-formatter.
- Keep the file banners: a line of 90 `#` characters at the top and bottom of each module,
  with a `# host_cassini/<file>.py` header (`.pyi` for a stub).

## Current state

- `scripts/run-all-checks.sh` is the single source of truth for the checks: ruff, flake8
  `E12`/`E13`, mypy on `tests/`, pytest, pyroma, stubtest, pip-audit, the Sphinx build
  (`-W -n`), codespell and PyMarkdown. `ruff format` is disabled.
  `.github/workflows/run-tests.yml` runs the same set. `scripts/setup-venv.sh` builds the
  `venv/` that the scripts expect; set `VENV` to use another.
- The `ObsArray` entry in `nitpick_ignore_regex` in `docs/conf.py` stays: the return type
  of `CassiniUVIS.from_index` names the alias, and oops documents it as data, so Sphinx,
  which looks up a docstring type as a class, finds no target for it.
- The type information is published in two stubs: `host_cassini/__init__.pyi` declares
  the three hosts in full, and `host_cassini/oops/__init__.pyi` re-exports them. `stubtest`
  checks them against the runtime in the check script and in CI, so adding, renaming or
  re-signing a public member means updating `host_cassini/__init__.pyi` in the same change.
  The `[tool.mypy] exclude`, the override list in `pyproject.toml` and
  `.stubtest-allowlist` keep it off the stub-less modules. Each `type: ignore[override]`
  marks a real mismatch with `oops.Host`: every `from_file` names its first parameter
  `fileinfo`, and every `from_index` returns an iterator narrower than the base class's.
- `docs/conf.py` resolves the short class names in docstrings (`FCPath`, `Observation`,
  ...) through intersphinx with `_SHORT_NAMES`. Add a name there when a nitpicky build
  reports a class from another RMS package.
- Coverage must stay at 100%, line and branch (`fail_under` in `pyproject.toml`, and the
  project and patch targets in `codecov.yml`). The ubuntu /
  Python 3.13 CI job uploads to Codecov and fails if the upload fails. The upload
  authenticates through GitHub OIDC (`use_oidc`), so it needs no `CODECOV_TOKEN` secret.
- Tests never touch SPICE kernels or spicedb. `tests/oops/conftest.py` replaces them with
  fakes for every test, and gives each test its own copy of the oops path, frame and body
  registries, so every test gets this automatically. A test that tracks a target with
  `tracker` needs a registered body; the `saturn_path` fixture provides SATURN.

## Architecture gotchas

- The oops support lives in the `host_cassini.oops` subpackage, one module per instrument
  (`iss.py`, `vims.py`, `uvis.py`). Each host class calls `_register()` at import
  time, and `oops/__init__.py` imports every instrument module. `Host.from_file()`
  dispatches through the registered hosts' `_detect_in_*` methods, so a host is invisible
  until `host_cassini.oops` (or its module) is imported.
- The hosts apply the standard overrides through `oops.Host._apply_overrides()` and
  `select` through `oops.Host._apply_select()`. `_apply_select()` needs a tuple, so UVIS
  wraps a single observation in one first. What the instruments share lives in
  `oops/_cassini.py`: `_pds3_options_with_defaults()`, the OBSERVATION_ID helpers
  `_cassini_obs_id_code()` and `_fix_cassini_ring_target()`, `_file_errors()`, the null
  handling of `_without_nulls()`, and `_label_dict()`, which gives a label's dates and
  times as the text that the label writes. Keep them out of `oops/__init__.py`, which the
  instrument modules can't import from without a circular import. The clock conversions
  `_Cassini.tdb_from_sclk()` and `_Cassini.sclk_from_tdb()` and the mission phase lookup
  `_Cassini.mission_phase()` are methods of `_Cassini`, as the clock and timeline
  functions of every host are methods of its mission class. The module constants, the
  mission phase table among them, precede the class.
- `_Cassini.insert_exposure_sclk()`, called from each instrument as it builds an
  observation, inserts `exposure_start_sclk`, `exposure_midtime_sclk` and
  `exposure_end_sclk`: the text of `cspyce.sce2s(-82, t)` for `obs.time[0]`, `obs.midtime`
  and `obs.time[1]` of the observation as built, so they follow a `cadence` or `timeshift`
  override. A subfield is left out only where `sce2s` reports `SPICE(VALUEOUTOFRANGE)` (a
  time outside the clock's partitions), as `ValueError` or `RuntimeError` depending on
  cspyce's error action. Every other clock error propagates, such as a missing clock
  kernel (`KeyError`, or `RuntimeError` under the RUNTIME action).
  `spacecraft_clock_start_count` and `spacecraft_clock_stop_count` stay the label's text.
- Times are given as the text that the label, the VICAR header or the index table
  writes, never as a `datetime`. A product label is read with `sources=True` for that
  text, and `_label_dict()` drops the `_source` entries unless the caller asked for them.
  The one change to an index row is the padding of the short ISS clock counts. The
  observation itself is built from the full-precision time that julian parses from that
  text.
- The `spice_to_frame` subfield is the rotation from the SPICE frame to the observation
  frame, which `Observation.get_spice_cmatrix()` and `set_spice_cmatrix()` apply. It is
  `_CMATRIX_ROTATION` in `iss.py` for ISS, whose camera frames are Cmatrix frames that
  flip the SPICE frames, and `oops.Matrix3.IDENTITY` for UVIS and VIMS, whose frames are
  the SPICE frames registered as they are.
- Every PDS3 product label is parsed with the "strict" method, after the host's
  `_correct_label_text()`, which corrects each defect that strict refuses in the current
  archive; there is no second try with another method. Index and supplement labels are
  read as written. Each `from_file` reads and interprets its files inside
  `_file_errors()`, which turns a failure into a host error naming the file; index rows
  get no such checks.
- Each host's public `initialize()` chooses the kernels. It is optional: `from_file()` and
  `from_index()` call it with the defaults, and after the first call later calls are
  ignored until `_reset()`.
- The `spice_frame_id` subfield is the frame ID from the Cassini frame kernel, not the
  instrument code from the instrument kernel; the two differ for UVIS HSP, HDAC and the
  solar ports. UVIS keeps them apart: `_FRAME_IDS` (frame kernel) for `spice_frame_id`,
  `_INSTRUMENT_IDS` (instrument kernel) for the FOV lookup in `initialize()`.
- TARGET_NAME repairs are per instrument: each module keeps its own
  `_TARGET_NAME_REPAIRS`. Don't merge them into `_cassini.py`.
- `host_cassini/__init__.py` imports the hosts lazily, through a PEP 562 `__getattr__`, so
  that importing `host_cassini` does not import oops. Keep any import of
  `host_cassini.oops` out of `host_cassini/__init__.py`.
- `_Cassini` in `host_cassini/oops/_cassini.py` is never instantiated; all its state
  lives in class attributes. CK and SPK kernels load lazily by "month": the 1997-10-01 to
  2017-10-01 mission is split into 240 equal periods, each padded by `SLOP`. Before `TOUR`
  the Jupiter system is used, after it the Saturn system. Whatever order the months load
  in, the furnished kernels of each kind keep the order of the full list kept in
  `CK_KERNELS` or `SPK_KERNELS`, the later taking precedence. With reconstructed
  pointing that list is `CAS-CK-CRUISE`, then `CAS-CK-RECONSTRUCTED`, then `CAS-CK-JUP`.
- Running anything needs a SPICE kernel database through `spicedb` (`SPICE_PATH`, or
  `$OOPS_RESOURCES/SPICE`, plus `SPICE_SQLITE_DB_NAME`). It must contain the kernel sets
  `CAS-SPK-*`, `CAS-CK-*`, `CAS-CK-CRUISE` and `CAS-CK-GAPFILL`. `spicedb` currently ships
  inside rms-oops.

## Repo etiquette

- Commit subjects are a plain, capitalized, imperative sentence with no type prefix and no
  trailing period. PRs are squash-merged onto `main`.
- Branch names: `<initials>_<YYMMDD>_<topic>`.
- Versions come from `setuptools_scm`; never hand-write a version.
