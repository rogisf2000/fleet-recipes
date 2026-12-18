"""Regression tests for FleetImporter._commit_and_push idempotency.

Covers the "nothing to commit" case: when the package YAML/scripts generated
for a version already match what's in the GitOps repo, _commit_and_push must
return False (graceful no-op) instead of letting `git commit` exit non-zero and
surfacing as "GitOps workflow failed" (which trips failed-run alerting).

Unlike most modules these import the real FleetImporter, so they stub autopkglib
and run git against throwaway local repos. No network access.
"""

import os
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

# PyYAML's libyaml C-extension currently segfaults on import under Python 3.14+.
# FleetImporter imports yaml, so guard.
if sys.version_info >= (3, 14):
    sys.stderr.write(
        "ERROR: Python {}.{} is not supported for this test suite. "
        "Use Python 3.13.\n".format(sys.version_info.major, sys.version_info.minor)
    )
    sys.exit(1)

# Stub the autopkglib module so FleetImporter imports without AutoPkg installed.
if "autopkglib" not in sys.modules:
    _stub = types.ModuleType("autopkglib")

    class _Processor:
        def __init__(self):
            self.env = {}

        def output(self, msg):
            pass

    class _ProcessorError(Exception):
        pass

    _stub.Processor = _Processor
    _stub.ProcessorError = _ProcessorError
    sys.modules["autopkglib"] = _stub

# GitOps mode imports boto3 when it starts; S3 is stubbed out below.
if "boto3" not in sys.modules:
    sys.modules["boto3"] = types.ModuleType("boto3")
    _botocore = types.ModuleType("botocore")
    _exceptions = types.ModuleType("botocore.exceptions")
    _exceptions.ClientError = type("ClientError", (Exception,), {})
    _exceptions.NoCredentialsError = type("NoCredentialsError", (Exception,), {})
    _botocore.exceptions = _exceptions
    sys.modules["botocore"] = _botocore
    sys.modules["botocore.exceptions"] = _exceptions

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "FleetImporter"))

import FleetImporter  # noqa: E402


def _git(repo, *args):
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True)


class TestCommitAndPushIdempotency(unittest.TestCase):
    """_commit_and_push returns False when there is nothing to commit."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)

        # Bare repo standing in for origin, so the push in the "changed" case
        # has somewhere to go without touching the network.
        self.remote = root / "remote.git"
        self.remote.mkdir()
        _git(self.remote, "init", "--bare", "-b", "main")

        # Working clone with the software + team YAML already committed.
        self.repo = root / "work"
        _git(root, "clone", str(self.remote), "work")
        _git(self.repo, "config", "user.email", "test@example.com")
        _git(self.repo, "config", "user.name", "Test")
        # Don't inherit the developer's global commit.gpgsign — signing has no
        # key available in the test environment and is irrelevant here.
        _git(self.repo, "config", "commit.gpgsign", "false")

        self.software_dir = self.repo / "lib/macos/software"
        self.software_dir.mkdir(parents=True)
        self.pkg_yaml = self.software_dir / "testapp.yml"
        self.pkg_yaml.write_text("name: TestApp\nversion: 1.0.0\n")
        self.team_yaml = self.repo / "teams/workstations.yml"
        self.team_yaml.parent.mkdir(parents=True)
        self.team_yaml.write_text("software:\n  packages: []\n")
        _git(self.repo, "add", "-A")
        _git(self.repo, "commit", "-m", "seed")
        _git(self.repo, "push", "origin", "main")

        self.fi = FleetImporter.FleetImporter()
        # package_yaml_path is passed relative to the team YAML (leading ../),
        # matching how _create_software_package_yaml returns it.
        self.package_yaml_path = "../lib/macos/software/testapp.yml"

    def tearDown(self):
        self._tmp.cleanup()

    def test_returns_false_when_nothing_to_commit(self):
        result = self.fi._commit_and_push(
            str(self.repo),
            "autopkg/testapp-1.0.0",
            "TestApp",
            "1.0.0",
            self.package_yaml_path,
            self.team_yaml,
            github_token="ghp_example_token",
        )
        self.assertIs(result, False)
        # No commit should have been created beyond the seed.
        log = subprocess.run(
            ["git", "log", "--oneline"],
            cwd=self.repo,
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertEqual(len(log.stdout.strip().splitlines()), 1)

    def test_returns_true_and_pushes_when_there_is_a_change(self):
        # Simulate a new version: change the package YAML so the index is dirty.
        self.pkg_yaml.write_text("name: TestApp\nversion: 2.0.0\n")
        result = self.fi._commit_and_push(
            str(self.repo),
            "autopkg/testapp-2.0.0",
            "TestApp",
            "2.0.0",
            self.package_yaml_path,
            self.team_yaml,
            github_token="ghp_example_token",
        )
        self.assertIs(result, True)
        # The new branch was pushed to the (bare) remote.
        branches = subprocess.run(
            ["git", "branch", "--list", "autopkg/testapp-2.0.0"],
            cwd=self.remote,
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertIn("autopkg/testapp-2.0.0", branches.stdout)


class TestGitOpsWorkflowWhenNothingToCommit(unittest.TestCase):
    """main() and _run_gitops_workflow when _commit_and_push has nothing to do.

    S3, the clone and GitHub are stubbed, as in test_gitops_automatic_install.
    git commands are recorded, and `git diff --cached --quiet` reports whether
    anything is staged.
    """

    def setUp(self):
        self.work = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.work, ignore_errors=True)
        self.pkg = self.work / "Example-1.2.pkg"
        self.pkg.write_bytes(b"pkg")

    def run_main(self, nothing_staged=True, **env):
        fi = FleetImporter.FleetImporter()
        self.messages = []
        fi.output = lambda msg, verbose_level=1: self.messages.append(msg)
        fi.env = {
            "gitops_mode": True,
            "pkg_path": str(self.pkg),
            "software_title": "Example App",
            "version": "1.2",
            "aws_s3_bucket": "bucket",
            "aws_cloudfront_domain": "cdn.example.com",
            "gitops_repo_url": "https://github.com/example/gitops.git",
            "github_token": "token",
            "self_service": False,
            **env,
        }
        for name, flags in fi.input_variables.items():
            if "default" in flags and name not in fi.env:
                fi.env[name] = flags["default"]

        repo = Path(tempfile.mkdtemp(dir=self.work))
        (repo / "fleets").mkdir()
        (repo / "fleets/workstations.yml").write_text("name: W\n")

        self.git_commands = []
        real_run = FleetImporter.subprocess.run

        def run(cmd, *args, **kwargs):
            self.git_commands.append(cmd[1] if cmd[:1] == ["git"] else cmd[0])
            returncode = 0
            if cmd == ["git", "diff", "--cached", "--quiet"]:
                returncode = 0 if nothing_staged else 1
            return types.SimpleNamespace(returncode=returncode, stdout="", stderr="")

        FleetImporter.subprocess.run = run
        self.addCleanup(setattr, FleetImporter.subprocess, "run", real_run)

        self.pull_requests = []
        fi._clone_gitops_repo = lambda *a: str(repo)
        fi._remote_branch_exists = lambda *a: False
        fi._extract_icon_from_pkg = lambda *a: None
        fi._upload_to_s3 = lambda *a: ("Example App/Example-1.2.pkg", True, False)
        fi._calculate_file_sha256 = lambda *a: "a" * 64
        fi._extract_bundle_id_from_pkg = lambda *a: "com.example.app"

        def create_pull_request(*a):
            self.pull_requests.append(a)
            return "https://github.com/example/gitops/pull/1"

        fi._create_pull_request = create_pull_request
        self.fi = fi
        fi.main()
        return fi.env

    def test_up_to_date_version_succeeds_without_a_pr_or_summary(self):
        env = self.run_main()
        self.assertEqual(self.pull_requests, [])
        self.assertEqual(env["pull_request_url"], "")
        self.assertNotIn("fleet_importer_summary_result", env)
        self.assertNotIn("commit", self.git_commands)
        self.assertNotIn("push", self.git_commands)
        self.assertIn("already up to date", "\n".join(self.messages))

    def test_changed_version_opens_a_pr_and_builds_the_summary(self):
        env = self.run_main(nothing_staged=False)
        self.assertEqual(len(self.pull_requests), 1)
        self.assertEqual(
            env["pull_request_url"], "https://github.com/example/gitops/pull/1"
        )
        self.assertIn("fleet_importer_summary_result", env)
        self.assertIn("push", self.git_commands)

    def test_failed_policy_with_nothing_to_commit_fails_the_run(self):
        def fail(*a, **k):
            raise RuntimeError("policy write failed")

        with mock.patch.object(
            FleetImporter.FleetImporter, "_create_or_update_policy_gitops", fail
        ):
            with self.assertRaisesRegex(
                FleetImporter.ProcessorError, "auto-update policy failed"
            ):
                self.run_main(automatic_update=True)
        self.assertEqual(self.pull_requests, [])

    def test_failed_policy_with_other_changes_still_opens_the_pr(self):
        # Matches the existing behavior: the package PR still opens, and the
        # policy failure is a warning.
        def fail(*a, **k):
            raise RuntimeError("policy write failed")

        with mock.patch.object(
            FleetImporter.FleetImporter, "_create_or_update_policy_gitops", fail
        ):
            env = self.run_main(nothing_staged=False, automatic_update=True)
        self.assertEqual(len(self.pull_requests), 1)
        self.assertIn("fleet_importer_summary_result", env)
        self.assertIn(
            "Failed to create auto-update policy YAML", "\n".join(self.messages)
        )


if __name__ == "__main__":
    unittest.main()
