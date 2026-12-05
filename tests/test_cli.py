from __future__ import annotations

import csv
import json
from pathlib import Path

import fitz
import pytest

from lankadocs.cli import load_config, main


def test_load_config_reads_repo_default() -> None:
    config_path = Path('configs/ingestion.toml')
    settings = load_config(config_path)
    assert settings['languages'] == 'sin+tam+eng'
    assert settings['dpi'] == 300
    assert settings['target'] == 2200


def test_load_config_rejects_missing_or_unknown_keys(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / 'missing.toml')

    bad_config = tmp_path / 'bad.toml'
    bad_config.write_text('[ocr]\nunknown_option = true\n', encoding='utf-8')
    with pytest.raises(ValueError, match='Unknown config key'):
        load_config(bad_config)


def test_cli_main_runs_with_config_and_overrides(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    raw_dir = tmp_path / 'raw'
    out_dir = tmp_path / 'processed'
    manifest_path = tmp_path / 'documents.csv'
    config_path = tmp_path / 'ingestion.toml'

    raw_dir.mkdir(parents=True)
    doc = fitz.open()
    page = doc.new_page()
    page.insert_textbox(fitz.Rect(72, 72, 520, 720), 'Sri Lanka Parliament Act English Text Sample. ' * 3)
    doc.save(raw_dir / 'act.pdf')
    doc.close()

    with manifest_path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=['document_id', 'file_name', 'title', 'publisher', 'languages', 'source_url', 'license'],
        )
        writer.writeheader()
        writer.writerow(
            {
                'document_id': 'act-01',
                'file_name': 'act.pdf',
                'title': 'Parliament Act',
                'publisher': 'Parliament',
                'languages': 'en',
                'source_url': 'https://example.org/act.pdf',
                'license': 'public-domain',
            }
        )

    config_path.write_text(
        f'[paths]\ninput_dir = "{raw_dir.as_posix()}"\n'
        f'output_dir = "{out_dir.as_posix()}"\n'
        f'manifest_path = "{manifest_path.as_posix()}"\n'
        '[ocr]\nenabled = false\n'
        '[chunking]\ntarget = 100\noverlap = 20\nminimum = 20\n',
        encoding='utf-8',
    )

    exit_code = main(['--config', str(config_path), '--json'])
    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload['pages'] == 1
    assert payload['chunks'] >= 1
    assert (out_dir / 'pages.jsonl').is_file()
    assert (out_dir / 'chunks.jsonl').is_file()


def test_cli_main_returns_nonzero_on_error(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = main(['--manifest', str(tmp_path / 'missing.csv')])
    assert exit_code == 1
    assert 'Error:' in capsys.readouterr().err
