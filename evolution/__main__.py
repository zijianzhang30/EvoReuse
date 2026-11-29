import argparse
import json
from pathlib import Path

from EvoReuse.skills.library import Library


def main():
    parser = argparse.ArgumentParser(description='Review and publish immutable skill versions.')
    parser.add_argument('--library', required=True, type=Path)
    sub = parser.add_subparsers(dest='command', required=True)
    add = sub.add_parser('register'); add.add_argument('package',type=Path)
    promote = sub.add_parser('promote'); promote.add_argument('candidate'); promote.add_argument('report',type=Path)
    freeze = sub.add_parser('freeze'); freeze.add_argument('destination',type=Path)
    args = parser.parse_args()
    lib = Library(args.library)
    if args.command == 'register':
        summary = lib.add_candidate(args.package).as_dict()
    elif args.command == 'promote':
        summary = lib.promote(args.candidate,json.loads(args.report.read_text())).as_dict()
    else:
        snapshot = lib.freeze(args.destination)
        summary = {'snapshot_sha256':snapshot.sha256,'path':str(snapshot.path),
                   'skills':[s.as_dict() for s in snapshot.skills]}
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
