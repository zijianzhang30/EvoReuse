"""CLI for the non-promotable local fixture; native verification is adapter driven."""

import argparse
import json
from pathlib import Path

from EvoReuse.adapters.mock import MockAdapter
from EvoReuse.skills.library import Library
from EvoReuse.verification.runner import verify_candidate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library-root', type=Path, required=True)
    parser.add_argument('--candidate', required=True, help='Frozen candidate ID or SHA-256.')
    parser.add_argument('--split', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='New verification artifact directory.')
    parser.add_argument('--adapter', choices=['mock'], default='mock')
    args = parser.parse_args()
    try:
        candidate = Library(args.library_root).get_candidate(args.candidate)
        report = verify_candidate(candidate, args.split, args.output, MockAdapter())
    except (KeyError, OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps({key: report[key] for key in ('passed', 'promotable', 'evidence_kind')},
                     ensure_ascii=False))
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
