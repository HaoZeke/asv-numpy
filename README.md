# Benchmark suite for NumPy

Archived Valgrind Cachegrind instruction-count benchmarks for NumPy releases, published through the [asv-tachyon](https://github.com/HaoZeke/asv_tachyon) viewer at [haozeke.github.io/asv-numpy](https://haozeke.github.io/asv-numpy/).

See `readme.org` for full setup, body-scope instrumentation, and dataset synchronization instructions.

## Overview

- Measures NumPy benchmark bodies with Valgrind Cachegrind instruction counts (`asv-body.conf.json`) and optional wall-clock runs (`asv-wallclock.conf.json`).
- Pins the stored result archive in `results-store.json` (`HaoZeke/asv-numpy-results`).
- Rebuilds and deploys the viewer to `gh-pages` from `main` and `develop` via `.github/workflows/publish.yml` and `scripts/publish_site.py`.

## Verification

```bash
python3 scripts/gen_cachegrind_suite.py --check
python3 -m unittest discover -s tests -v
```

## License

Released under the terms in `LICENSE`.
