#!/usr/bin/env python3
"""Tests for the host names `sweeplib` puts in records and passes to `mac-run`.

    python3 .github/scripts/test_sweeplib.py
"""

import importlib.util
import os
import re
import subprocess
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


class TestMacRunStatus(unittest.TestCase):
    """What `bench_mesh_operators` makes of `mac-run --status`.

    The samples were captured from `mac-run`, with the names it knows the Macs by
    replaced by `node-1` and `node-2`. `reason` goes into a committed record, so
    those names must not be in it.
    """

    LABELS = """\
node-1   macos-arm64-a  OK    active=0/3 load=1.00 free=99G
node-2   macos-arm64-b  BAD   active=-/3 load=0 free=0G node-2: cargo -V failed/hung
"""
    NO_LABELS = """\
node-1   OK    active=0/3 load=1.00 free=99G
node-2   DOWN  active=-/3 load=0 free=0G ssh: connect to host node-2 port 22: No route to host
"""
    HEADER = """\
HOST     SLOTS  LABEL          STATE  REASON
node-1   0/3    macos-arm64-a  OK
node-2   3/3    macos-arm64-b  BAD    not OK: cargo -V failed/hung
"""

    def hosts(self, text):
        path = Path(__file__).resolve().parents[2] / "examples/bench_mesh_operators/sweep.py"
        spec = importlib.util.spec_from_file_location("mesh_operators_sweep", path)
        sweep = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sweep)
        done = subprocess.CompletedProcess([], 0, stdout=text, stderr="")
        with mock.patch.object(sweep.subprocess, "run", return_value=done):
            ok, bad, _ = sweep.mac_run_hosts()
        self.assertNotIn("node-", " ".join(ok + bad))
        return ok, bad

    def test_with_the_label_column(self):
        ok, bad = self.hosts(self.LABELS)
        self.assertEqual(ok, ["macos-arm64-a"])
        self.assertEqual(len(bad), 1)
        self.assertRegex(bad[0], r"^macos-arm64-b BAD: .*cargo -V failed/hung$")

    def test_without_labels_no_name_is_reported(self):
        ok, bad = self.hosts(self.NO_LABELS)
        self.assertEqual(ok, ["macos-arm64"])
        self.assertRegex(bad[0], r"^macos-arm64 DOWN: .*No route to host$")

    def test_columns_are_found_by_the_header(self):
        ok, bad = self.hosts(self.HEADER)
        self.assertEqual(ok, ["macos-arm64-a"])
        self.assertRegex(bad[0], r"^macos-arm64-b BAD: .*cargo -V failed/hung$")

    def test_no_output_is_no_host(self):
        self.assertEqual(self.hosts(""), ([], []))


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
