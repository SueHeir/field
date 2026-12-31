#!/usr/bin/env python3
"""Tests for the host names `sweeplib` puts in records and passes to `mac-run`.

    python3 .github/scripts/test_sweeplib.py
"""

import contextlib
import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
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


# What real error text can carry: an address, a login, a home path, a Mac's own name.
PRIVATE = ("192.0.2.", "someone", "/Users/", "/home/", "node-")
SSH_ERROR = ("ssh: connect to host 192.0.2.7 port 22: No route to host; "
             "someone@192.0.2.8: Permission denied (publickey); "
             "/Users/someone/compute/env.sh; see also node-1 and node-2")


def load_sweep(bench):
    path = Path(__file__).resolve().parents[2] / "examples" / bench / "sweep.py"
    spec = importlib.util.spec_from_file_location(bench + "_sweep", path)
    sweep = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sweep)
    return sweep


class TestMacRunStatus(unittest.TestCase):
    """What `mac_run_status` makes of `mac-run --status`.

    The samples have the form `mac-run` prints, with the names it knows the Macs
    by replaced by `node-1` and `node-2`.
    """

    def read(self, text):
        found = sweeplib.mac_run_status(text)
        for word in PRIVATE:
            self.assertNotIn(word, repr(found))
        return found

    def line(self, rest, state="DOWN", label="macos-arm64-b  "):
        return f"node-2   {label}{state:5s} active=-/3 load=0 free=0G {rest}\n"

    def test_with_the_label_column(self):
        text = ("node-1   macos-arm64-a  OK    active=0/3 load=1.00 free=99G\n"
                + self.line("cargo -V failed/hung: timeout", "BAD"))
        self.assertEqual(self.read(text), [("macos-arm64-a", "OK", ""),
                                           ("macos-arm64-b", "BAD", "cargo check failed")])

    def test_without_labels(self):
        self.assertEqual(self.read(self.line("No route to host", label="")),
                         [("macos-arm64", "DOWN", "not reachable")])

    def test_columns_are_found_by_the_header(self):
        text = ("HOST     SLOTS  LABEL          STATE  REASON\n"
                "node-1   0/3    macos-arm64-a  OK\n"
                "node-2   3/3    macos-arm64-b  BAD    not OK: cargo -V failed/hung\n")
        self.assertEqual(self.read(text), [("macos-arm64-a", "OK", ""),
                                           ("macos-arm64-b", "BAD", "cargo check failed")])

    def test_the_reason_is_one_of_a_closed_list(self):
        for text, reason in (
                ("ssh: connect to host 192.0.2.7 port 22: No route to host", "not reachable"),
                ("ssh: connect to host 192.0.2.7 port 22: Connection refused", "not reachable"),
                ("ssh: Could not resolve hostname node-1: Name or service not known", "not reachable"),
                ("no response (timeout)", "not reachable"),
                ("someone@192.0.2.8: Permission denied (publickey).", "login refused"),
                ("Host key verification failed.", "login refused"),
                ("cargo -V failed/hung: /Users/someone/.cargo/bin/cargo: timeout", "cargo check failed"),
                ("no /Users/someone/compute/env.sh, ask node-1", "not usable"),
                ("", "not usable")):
            self.assertEqual(self.read(self.line(text)), [("macos-arm64-b", "DOWN", reason)], text)

    def test_only_words_before_active_give_label_and_state(self):
        skip = "node-2   macos-arm64-b  SKIP  active=-/3 load=0 free=0G last probe OK\n"
        self.assertEqual(self.read(skip), [])
        self.assertEqual(self.read("node-2 macos-arm64-b SKIP last probe OK\n"), [])
        self.assertEqual(self.read(self.line("macos-arm64-a is OK", label="")),
                         [("macos-arm64", "DOWN", "not usable")])
        self.assertEqual(self.read(self.line("", label="macos-arm64@192.0.2.7 ")),
                         [("macos-arm64", "DOWN", "not usable")])

    def test_no_output_is_no_host(self):
        self.assertEqual(self.read(""), [])


@unittest.skipUnless(os.name == "posix", "the fake mac-run is a shell script")
class TestMeshOperatorsRecord(unittest.TestCase):
    """`bench_mesh_operators` run against a fake `mac-run` that prints private text.

    The record and the figure are committed, so nothing of that text may reach them.
    """

    OK = "node-1   macos-arm64-a  OK    active=0/3 load=1.00 free=99G"
    DOWN = f"node-2   macos-arm64-b  DOWN  active=-/3 load=0 free=0G {SSH_ERROR}"

    def run_sweep(self, status, probe_rc=0, run=None):
        """Every case fails with the private text. Returns the record and the screen."""
        sweep = load_sweep("bench_mesh_operators")
        with tempfile.TemporaryDirectory(prefix="someone-") as tmp:
            fake = Path(tmp) / "mac-run"
            fake.write_text("#!/bin/sh\n"
                            f"if [ \"$1\" = --status ]; then echo '{status}'; exit 0; fi\n"
                            f"echo '{SSH_ERROR}' >&2\n"
                            f"for a; do [ \"$a\" = true ] && exit {probe_rc}; done\n"
                            "exit 255\n")
            fake.chmod(0o755)
            os.mkdir(os.path.join(tmp, "plots"))
            screen = io.StringIO()
            local_case = lambda f, n, local: (101, "", SSH_ERROR)  # noqa: E731
            patches = [mock.patch.object(sweep, "MAC_RUN", str(fake)),
                       mock.patch.object(sweep, "SCRIPT_DIR", tmp),
                       mock.patch.object(sweep, "prebuild"),
                       mock.patch.object(sys, "argv", ["sweep.py"])]
            if run or probe_rc or " OK " not in status:
                patches.append(mock.patch.object(sweep, "run_case", run or local_case))
            with contextlib.ExitStack() as stack:
                for patch in patches:
                    stack.enter_context(patch)
                stack.enter_context(contextlib.redirect_stdout(screen))
                stack.enter_context(contextlib.redirect_stderr(screen))
                self.assertEqual(sweep.main(), 1)
            record = Path(tmp, "results", "operators.json").read_text()
            plot = Path(tmp, "plots", "mesh_operators.svg").read_text()
        for word in PRIVATE + (tmp, "Permission", "No route"):
            self.assertNotIn(word, record)
            self.assertNotIn(word, plot)
        return json.loads(record), screen.getvalue()

    def test_failed_remote_cases_record_only_the_exit_code(self):
        record, screen = self.run_sweep(self.OK)
        self.assertEqual(record["dispatch"]["path"], "mac-run")
        self.assertIn("macos-arm64-a", record["dispatch"]["reason"])
        self.assertIn("uniform n=8: exit 255", record["failures"])
        self.assertIn(SSH_ERROR, screen)

    def test_no_usable_mac_gives_label_state_and_fixed_reason(self):
        record, screen = self.run_sweep(self.DOWN)
        self.assertEqual(record["dispatch"]["path"], "local")
        self.assertRegex(record["dispatch"]["reason"],
                         r"^no Mac reports OK \(macos-arm64-b DOWN: (login refused|not reachable)\)$")
        self.assertIn("uniform n=8: exit 101", record["failures"])
        self.assertIn(SSH_ERROR, screen)

    def test_a_failed_probe_job_records_only_the_exit_code(self):
        record, screen = self.run_sweep(self.OK, probe_rc=255)
        self.assertEqual(record["dispatch"]["probe_rc"], 255)
        self.assertRegex(record["dispatch"]["reason"], r"^probe job exited 255: ")
        self.assertIn(SSH_ERROR, screen)

    def test_a_case_that_raises_records_only_the_kind_of_error(self):
        def run(family, n, local):
            raise subprocess.TimeoutExpired(["/home/someone/mac-run", "node-1"], 5)
        record, screen = self.run_sweep(self.OK, run=run)
        self.assertIn("uniform n=8: case raised TimeoutExpired", record["failures"])
        self.assertIn("/home/someone/mac-run", screen)

    def test_a_missing_mac_run_is_recorded_without_its_path(self):
        sweep = load_sweep("bench_mesh_operators")
        with mock.patch.object(sweep, "MAC_RUN", "/home/someone/mac-run"):
            usable, why, _ = sweep.probe_mac_run()
        self.assertFalse(usable)
        self.assertEqual(why, "no executable mac-run")

    def test_a_status_or_probe_that_does_not_finish(self):
        sweep = load_sweep("bench_mesh_operators")
        late = subprocess.TimeoutExpired(["/home/someone/mac-run"], 5)
        done = subprocess.CompletedProcess([], 0, stdout=self.OK, stderr="")
        for results in ([late], [done, late]):
            with mock.patch.object(sweep.os, "access", return_value=True), \
                    mock.patch.object(sweep.subprocess, "run", side_effect=results), \
                    contextlib.redirect_stdout(io.StringIO()):
                usable, why, _ = sweep.probe_mac_run()
            self.assertFalse(usable)
            self.assertIn("TimeoutExpired", why)
            self.assertNotIn("someone", why)


class TestGhostBandRecord(unittest.TestCase):
    def test_a_case_that_raises_records_only_the_kind_of_error(self):
        sweep = load_sweep("bench_ghost_band_bc_order")
        def run_case(family, ratio, n, local):
            if family == "map":  # without these the sweep stops before the record
                dq = 0.0 if ratio == "1.0" else 1.0 / n
                return 0, f"HOST host=label arch=x\nMESH grade_dq={dq} spread=1\n", ""
            raise subprocess.TimeoutExpired(["/home/someone/mac-run", "node-1"], 5)

        screen = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(sweep, "SCRIPT_DIR", tmp), \
                mock.patch.object(sweep, "prebuild"), \
                mock.patch.object(sweep, "run_case", run_case), \
                mock.patch.object(sweep, "figure"), \
                mock.patch.object(sys, "argv", ["sweep.py", "--local"]), \
                contextlib.redirect_stdout(screen), contextlib.redirect_stderr(screen):
            with self.assertRaises(SystemExit) as stop:
                sweep.main()
            record = Path(tmp, "results", "ghost_band_bc_order.json").read_text()
        self.assertEqual(stop.exception.code, 1)
        self.assertIn("raised TimeoutExpired", record)
        for word in PRIVATE:
            self.assertNotIn(word, record)
        self.assertIn("/home/someone/mac-run", screen.getvalue())


class TestAmrConservationFigure(unittest.TestCase):
    def title(self, *results):
        sweep = load_sweep("bench_amr_conservation")
        svg = sweep.svg_plot({}, {}, [(f"gate {i}", ok, "") for i, ok in enumerate(results)])
        return re.search(r"2:1 jump &#8212; (\w+)</text>", svg).group(1)

    def test_the_title_gives_the_result_of_the_gates(self):
        self.assertEqual(self.title(True, True), "PASS")
        self.assertEqual(self.title(True, False), "FAIL")
        self.assertEqual(self.title(False, False), "FAIL")


@unittest.skipUnless(os.name == "posix", "shell scripts")
class TestDownstreamLogs(unittest.TestCase):
    """The logs of the two downstream scripts are committed. They hold the script's
    own summary and no output of cargo, git or ssh, in good and in failing runs."""

    ROOT = Path(__file__).resolve().parents[2]
    PRIVATE_LINE = "ssh: 192.0.2.7 someone@node-1 /Users/someone/x"
    TOTALS = "3 passed; {} failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.01s"
    CARGO = """#!/bin/sh
case "$1" in
  tree) echo "field_core v0.1.0 ($(dirname "$PWD")/field/crates/field_core)" ;;
  -V) echo "cargo 1" ;;
  *) printf 'stray bytes: \\000 \\377\\n'
     echo "error: $PRIVATE_LINE in $PWD" >&2
     echo "test result: $PRIVATE_LINE"
     if [ "$RC" = 0 ]; then echo "test result: ok. $GOOD"; else
       echo "test cfd::tests::r2_case ... FAILED"
       echo "test top - should panic ... FAILED"
       echo "test src/lib.rs - Mesh::new (line 12) ... FAILED"
       echo "test $PRIVATE_LINE ... FAILED"
       echo "test result: FAILED. $BAD"
     fi
     exit "$RC" ;;
esac
"""
    GIT = """#!/bin/sh
echo "$PRIVATE_LINE" >&2
for last; do :; done
[ "$1" != clone ] || mkdir -p "$last"
[ "$1" = clone ] || echo 0123abc
"""
    SINGLE = """#!/bin/sh
echo "$PRIVATE_LINE"
echo "$PRIVATE_LINE" >&2
exit "$RC"
"""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="someone-")
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name).resolve()
        for name, text in (("bin/cargo", self.CARGO), ("bin/git", self.GIT),
                           ("bin/rustc", "#!/bin/sh\necho rustc 1\n"),
                           ("scripts/check_efvm_downstream.sh", self.SINGLE)):
            self.write(name, text)
        shutil.copy2(self.ROOT / ".github/scripts/check_downstream_matrix.sh", self.home / "scripts")
        (self.home / "field/crates/field_core").mkdir(parents=True)
        (self.home / "field/crates/field_core/Cargo.toml").touch()

    def write(self, name, text):
        path = self.home / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(text)
        path.chmod(0o755)

    def run_script(self, script, *args, rc):
        env = {**os.environ, "PATH": f"{self.home / 'bin'}:{os.environ['PATH']}", "RC": str(rc),
               "PRIVATE_LINE": self.PRIVATE_LINE, "GOOD": self.TOTALS.format(0),
               "BAD": self.TOTALS.format(1), "MAC_RUN_HOST": "label"}
        return subprocess.run(["bash", str(script), *map(str, args)], env=env, text=True, errors="replace",
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT)

    def assert_clean(self, text):
        for word in PRIVATE + ("ssh", str(self.home)):
            self.assertNotIn(word, text)

    def test_downstream_gates(self):
        script = self.ROOT / "examples/bench_gmg_poisson/downstream_gates.sh"
        for rc, verdict in ((0, "ok"), (101, "FAILED")):
            with self.subTest(rc=rc):
                stage = self.home / f"stage{rc}"
                done = self.run_script(script, self.home / "field", stage, rc=rc)
                self.assertEqual(done.returncode, 1 if rc else 0)
                self.assertIn(self.PRIVATE_LINE, done.stdout)
                log = (stage / "gate.log").read_text()
                self.assert_clean(log)
                self.assertEqual(log.count(f"test result: {verdict}. "), 2)
                self.assertIn(f"field_test={rc} efvm_build={rc} efvm_test={rc}", log)
                self.assertIn("field test totals: passed=3", log)
                for line in ("  test cfd::tests::r2_case ... FAILED\n",
                             "  test top - should panic ... FAILED\n",
                             "  2 more failed, named in the full log only\n"):
                    self.assertEqual(log.count(line), 2 if rc else 0, line)
                self.assertNotIn("lib.rs", log)
                self.assertEqual((stage / ".gitignore").read_text(), "*\n")
                logs = sorted(p.name for p in stage.glob("*.log"))
                self.assertEqual(logs, ["efvm_build.full.log", "efvm_test.full.log",
                                        "efvm_update.full.log", "field_test.full.log", "gate.log"])
                self.assertIn(self.PRIVATE_LINE, (stage / "efvm_build.full.log").read_text(errors="replace"))
                self.assertIn(b"\x00 \xff", (stage / "efvm_test.full.log").read_bytes())
                shown = done.stdout.split("--- efvm_test failures")[1]
                self.assertEqual("test cfd::tests::r2_case ... FAILED" in shown, bool(rc))
                self.assertNotIn("binary file matches", done.stdout)
                self.assertIn(f"{0 if rc else 1} FIELD crates in efvm's graph: ", log)

    def test_a_mistyped_path_is_not_in_the_log(self):
        script = self.ROOT / "examples/bench_gmg_poisson/downstream_gates.sh"
        self.write("bin/git", self.GIT + '[ "$3" != checkout ] || exit 1\n')
        done = self.run_script(script, self.home / "no-such-tree", self.home / "stage", rc=0)
        self.assertEqual(done.returncode, 2)
        self.assert_clean((self.home / "stage/gate.log").read_text())

    def test_downstream_matrix(self):
        for rc, verdict in ((0, "PASS"), (101, "FAIL")):
            with self.subTest(rc=rc):
                log = self.home / "logs" / f"m{rc}.log"
                done = self.run_script(
                    self.home / "scripts/check_downstream_matrix.sh", "--log", log, "--arm", "efvm",
                    "--field", self.home / "field", "--grass", self.home / "field",
                    "--efvm", self.home / "field", "--scratch-root", self.home / "tmp", rc=rc)
                self.assertEqual(done.returncode, 1 if rc else 0)
                self.assertIn(self.PRIVATE_LINE, done.stdout)
                text = log.read_text()
                self.assert_clean(text)
                self.assertRegex(text, rf"(?m)^efvm +dev_field_efvm +{verdict} +{rc} ")
                self.assertIn("rustc 1", text)
                self.assertIn("0123abc", text)
                self.assertTrue(text.endswith(f"Exit code: {1 if rc else 0}\n"))
                self.assertIn(self.PRIVATE_LINE, log.with_suffix(".full.log").read_text())

    # Skipped in a copy made by mac-run, but never in CI: TestGitIsThere fails there.
    @unittest.skipUnless((ROOT / ".git").exists(), "asks git, and this copy has no .git "
                                                   "(mac-run leaves it out)")
    def test_git_ignores_the_full_logs(self):
        for name in ("examples/bench_gmg_poisson/gates/new/field_test.full.log",
                     ".github/scripts/downstream_gate_baseline.full.log"):
            done = subprocess.run(["git", "check-ignore", "-q", name], cwd=self.ROOT)
            self.assertEqual(done.returncode, 0, name)


class TestGitIsThere(unittest.TestCase):
    def test_ci_does_not_skip_the_test_that_asks_git(self):
        if os.environ.get("CI"):
            self.assertTrue((TestDownstreamLogs.ROOT / ".git").exists(),
                            "CI has no .git, so the test that asks git would be skipped")


class TestAmrConservationNote(unittest.TestCase):
    def test_a_failed_case_gives_only_its_exit_code(self):
        sweep = load_sweep("bench_amr_conservation")
        done = subprocess.CompletedProcess([], 101, stdout="", stderr=SSH_ERROR)
        screen = io.StringIO()
        with mock.patch.object(sweep.subprocess, "run", return_value=done), \
                contextlib.redirect_stderr(screen):
            _, _, _, note = sweep.run_case("noref", 16)
        self.assertEqual(note, "exit 101")
        self.assertIn(SSH_ERROR, screen.getvalue())


class TestMultigridFigures(unittest.TestCase):
    """The badges of the multigrid figures say how many cases met the band."""

    def badge(self, *verdicts, failed=False, figure="omega"):
        sweep = load_sweep("bench_multigrid_vcycle")
        rows = [{"geometry": "uniform", "levels": 3 + i, "schedule": "V(1,1)", "prolong": "bilinear",
                 "smoother": "jacobi", "rho_asym": 0.5, "band_asym": 0.6, "verdict": v}
                for i, v in enumerate(verdicts)]
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "omega.svg")
            with contextlib.redirect_stdout(io.StringIO()):
                if figure == "omega":
                    sweep.fig_omega(rows, rows, failed, path)
                else:
                    # kind "factor", but none of the 4-level V(1,1) cases that it draws
                    sweep.fig_history([({"kind": "factor", "schedule": "2_1", "levels": 3}, r)
                                       for r in rows], failed, path)
            title, badge = re.findall(r'font-size="19"[^>]*>([^<]*)</text>', Path(path).read_text())
            return badge

    def test_missed_bands_are_not_a_pass(self):
        for figure in ("omega", "history"):
            with self.subTest(figure):
                self.assertEqual(self.badge("PASS", "FAIL", "FAIL", figure=figure), "1/3 IN BAND")
                self.assertEqual(self.badge("FAIL", "FAIL", figure=figure), "0/2 IN BAND")
                self.assertEqual(self.badge("PASS", "PASS", figure=figure), "PASS")

    def test_a_broken_pin_is_a_fail(self):
        for figure in ("omega", "history"):
            with self.subTest(figure):
                self.assertEqual(self.badge("PASS", "FAIL", failed=True, figure=figure), "FAIL")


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
