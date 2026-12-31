#!/usr/bin/env python3
"""Tests for the host names `sweeplib` puts in records and passes to `mac-run`.

    python3 .github/scripts/test_sweeplib.py
"""

import os
import sys
import unittest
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


if __name__ == "__main__":
    unittest.main()
