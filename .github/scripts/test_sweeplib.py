#!/usr/bin/env python3
"""Tests for the host names `sweeplib` puts in records and passes to `mac-run`.

    python3 .github/scripts/test_sweeplib.py
"""

import os
import re
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import sweeplib


class TestHostLabel(unittest.TestCase):
    def label(self, given, system="Linux", machine="x86_64"):
        env = {"MAC_RUN_HOST": given, "HOSTNAME": "private-name"}
        with mock.patch.dict(os.environ, env), \
                mock.patch("platform.node", return_value="private-name"), \
                mock.patch("platform.system", return_value=system), \
                mock.patch("platform.machine", return_value=machine):
            return sweeplib.host_label()

    def test_a_given_label_wins(self):
        self.assertEqual(self.label("node-a"), "node-a")

    def test_the_default_is_the_platform_not_the_machine_name(self):
        self.assertEqual(self.label(""), "linux-x86_64")
        self.assertEqual(self.label("", "Darwin", "arm64"), "macos-arm64")


class TestMacRunHosts(unittest.TestCase):
    def test_hosts_come_from_the_environment(self):
        with mock.patch.dict(os.environ, {"MAC_RUN_HOSTS": "a b"}):
            self.assertEqual(sweeplib.mac_run_hosts(), ["a", "b"])
        with mock.patch.dict(os.environ, {"MAC_RUN_HOSTS": ""}):
            self.assertEqual(sweeplib.mac_run_hosts(), ["auto"])


class TestNoMachineName(unittest.TestCase):
    """Only `host_label` may say where a record was made. See its docstring."""

    READS = re.compile(r"hostname|nodename|getfqdn|platform\.(node|uname)\b|uname\(\)\[1\]"
                       r"|\buname +(-[a-z]*[an]|--(all|nodename))", re.I)
    ALLOWED = {"test_sweeplib.py", "test_benchcompare.py"}  # tests that fake or search for a machine name

    def test_no_script_or_program_reads_the_machine_name(self):
        root = Path(__file__).resolve().parents[2]
        found, seen = [], 0
        for path in (p for d in ("examples", "crates", ".github/scripts") for p in (root / d).rglob("*")):
            if path.suffix not in (".py", ".rs", ".sh", ".c") or path.name in self.ALLOWED:
                continue
            seen += 1
            for n, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
                if self.READS.search(line):
                    found.append(f"{path.relative_to(root)}:{n}: {line.strip()}")
        self.assertGreater(seen, 0)
        self.assertEqual(found, [], "use host_label() instead")


if __name__ == "__main__":
    unittest.main()
