"""Headless measurement file operations: python -m tmanual --help."""
import argparse
from tmanual.storage import import_legacy_pickle, load_document, ValidationError
from tmanual.exports import export_csv, export_json


def main():
    parser = argparse.ArgumentParser(description='TManual versioned measurements')
    commands = parser.add_subparsers(dest='command', required=True)
    importer = commands.add_parser('import-legacy', help='import a trusted local pickle without modifying it')
    importer.add_argument('source')
    importer.add_argument('destination')
    checker = commands.add_parser('validate')
    checker.add_argument('source')
    exporter = commands.add_parser('export')
    exporter.add_argument('source')
    exporter.add_argument('destination')
    exporter.add_argument('--format', choices=['csv', 'json'], default='csv')
    exporter.add_argument('--physical', action='store_true', help='require physical calibration for CSV lengths')
    args = parser.parse_args()
    try:
        if args.command == 'import-legacy':
            import_legacy_pickle(args.source, args.destination)
        else:
            document = load_document(args.source)
            if args.command == 'export':
                if args.format == 'json':
                    export_json(document, args.destination)
                else:
                    export_csv(document, args.destination, physical=args.physical)
    except (ValidationError, OSError) as exc:
        parser.exit(1, str(exc) + '\n')
    print('Finished: ' + args.command)


if __name__ == '__main__':
    main()
