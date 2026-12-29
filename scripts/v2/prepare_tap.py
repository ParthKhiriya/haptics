"""Read the tap sounds (finger and steel tip) from the raw files into cache/v2/tap_sounds.npz (git-ignored).

    python scripts/v2/prepare_tap.py [--force]

Reads one raw file per material (184 files, a few minutes). Needed once, for the tap candidates of improve.py.
"""
from __future__ import annotations

import sys

from haptics.v2.common import open_run, parser
from haptics.v2.tap import build_tap_cache


def main(argv=None) -> int:
    ap = parser(__doc__)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    run = open_run(args)
    path = run.feat / "tap_sounds.npz"
    if path.exists() and not args.force:
        print(f"{path} exists (use --force to rebuild)")
    else:
        build_tap_cache(run.cfg.dataset_184_root, path)
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
