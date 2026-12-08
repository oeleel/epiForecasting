"""Tests for scripts/comparison/run_tsci_batch.py: the --shard split across GPU jobs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.comparison.run_tsci_batch import _parse_shard  # noqa: E402


def test_parse_shard_returns_index_and_count():
    assert _parse_shard("2/5") == (2, 5)


def test_parse_shard_rejects_index_out_of_range():
    with pytest.raises(argparse.ArgumentTypeError, match="0 <= I < N"):
        _parse_shard("5/5")


def test_parse_shard_rejects_non_integer_text():
    with pytest.raises(argparse.ArgumentTypeError, match="'a/2'"):
        _parse_shard("a/2")


def test_parse_shard_rejects_missing_count():
    with pytest.raises(argparse.ArgumentTypeError, match="'1'"):
        _parse_shard("1")
