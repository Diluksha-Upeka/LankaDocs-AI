from __future__ import annotations

import argparse
import json
import sys
import tomllib
from pathlib import Path
from typing import Any, Sequence

from .ingestion import ingest

DEFAULT_SETTINGS: dict[str, Any] = {
    'input_dir': 'data/raw',
    'output_dir': 'data/processed',
    'manifest_path': 'data/manifests/documents.csv',
    'ocr_enabled': True,
    'languages': 'sin+tam+eng',
    'dpi': 300,
    'minimum_native': 40,
    'target': 2200,
    'overlap': 300,
    'minimum': 80,
}

_SECTION_MAP: dict[str, dict[str, str]] = {
    'paths': {
        'input_dir': 'input_dir',
        'output_dir': 'output_dir',
        'manifest_path': 'manifest_path',
    },
    'ocr': {
        'enabled': 'ocr_enabled',
        'ocr_enabled': 'ocr_enabled',
        'languages': 'languages',
        'dpi': 'dpi',
        'minimum_native': 'minimum_native',
    },
    'chunking': {
        'target': 'target',
        'overlap': 'overlap',
        'minimum': 'minimum',
    },
}


def load_config(path: Path) -> dict[str, Any]:
    """Load ingestion settings from a TOML configuration file."""
    if not path.is_file():
        raise FileNotFoundError(f'Config file not found: {path}')
    with path.open('rb') as handle:
        raw = tomllib.load(handle)

    settings = dict(DEFAULT_SETTINGS)
    for key, value in raw.items():
        if key in _SECTION_MAP and isinstance(value, dict):
            mapping = _SECTION_MAP[key]
            for subkey, subvalue in value.items():
                if subkey not in mapping:
                    raise ValueError(f'Unknown config key [{key}].{subkey}')
                settings[mapping[subkey]] = subvalue
        elif key in DEFAULT_SETTINGS:
            settings[key] = value
        else:
            raise ValueError(f'Unknown config key: {key}')
    return settings


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for ``lankadocs-ingest``."""
    parser = argparse.ArgumentParser(
        prog='lankadocs-ingest',
        description='Ingest multilingual Sri Lankan PDFs into page and chunk JSONL files.',
    )
    parser.add_argument(
        '--config',
        type=Path,
        default=None,
        help='Optional TOML config file (e.g. configs/ingestion.toml).',
    )
    parser.add_argument('--input-dir', type=Path, default=None, help='Directory containing raw PDFs.')
    parser.add_argument('--output-dir', type=Path, default=None, help='Directory for JSONL outputs.')
    parser.add_argument('--manifest', type=Path, default=None, help='Path to documents.csv manifest.')
    parser.add_argument(
        '--ocr',
        action=argparse.BooleanOptionalAction,
        default=None,
        help='Enable or disable OCR fallback when native PDF text is unusable.',
    )
    parser.add_argument(
        '--languages',
        default=None,
        help='Tesseract OCR language specification (default: sin+tam+eng).',
    )
    parser.add_argument('--dpi', type=int, default=None, help='Rasterization DPI for OCR.')
    parser.add_argument(
        '--minimum-native',
        type=int,
        default=None,
        help='Minimum visible characters before falling back to OCR.',
    )
    parser.add_argument('--chunk-target', type=int, default=None, help='Target chunk size in characters.')
    parser.add_argument('--chunk-overlap', type=int, default=None, help='Overlap between consecutive chunks.')
    parser.add_argument('--chunk-minimum', type=int, default=None, help='Minimum chunk length in characters.')
    parser.add_argument(
        '--json',
        action='store_true',
        help='Print a machine-readable JSON ingestion summary.',
    )
    return parser


def resolve_settings(args: argparse.Namespace) -> dict[str, Any]:
    """Merge defaults, optional TOML config, and explicit CLI overrides."""
    settings = load_config(args.config) if args.config is not None else dict(DEFAULT_SETTINGS)
    overrides = {
        'input_dir': args.input_dir,
        'output_dir': args.output_dir,
        'manifest_path': args.manifest,
        'ocr_enabled': args.ocr,
        'languages': args.languages,
        'dpi': args.dpi,
        'minimum_native': args.minimum_native,
        'target': args.chunk_target,
        'overlap': args.chunk_overlap,
        'minimum': args.chunk_minimum,
    }
    for key, value in overrides.items():
        if value is not None:
            settings[key] = value
    settings['input_dir'] = Path(settings['input_dir'])
    settings['output_dir'] = Path(settings['output_dir'])
    settings['manifest_path'] = Path(settings['manifest_path'])
    return settings


def main(argv: Sequence[str] | None = None) -> int:
    """Run the LankaDocs ingestion CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        settings = resolve_settings(args)
        pages, chunks = ingest(
            input_dir=settings['input_dir'],
            output_dir=settings['output_dir'],
            manifest_path=settings['manifest_path'],
            ocr_enabled=bool(settings['ocr_enabled']),
            languages=str(settings['languages']),
            dpi=int(settings['dpi']),
            minimum_native=int(settings['minimum_native']),
            target=int(settings['target']),
            overlap=int(settings['overlap']),
            minimum=int(settings['minimum']),
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f'Error: {exc}', file=sys.stderr)
        return 1

    output_dir: Path = settings['output_dir']
    summary = {
        'pages': len(pages),
        'chunks': len(chunks),
        'pages_path': str(output_dir / 'pages.jsonl'),
        'chunks_path': str(output_dir / 'chunks.jsonl'),
    }
    if args.json:
        print(json.dumps(summary, ensure_ascii=False))
    else:
        print(
            f"Ingested {summary['pages']} page(s) and {summary['chunks']} chunk(s) into {output_dir}"
        )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
