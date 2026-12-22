"""Tests for safari/install.sh, safari/uninstall.sh and safari/build_release.sh.

The scripts run for real, but sandboxed:
- HOME points to pytest's tmp_path, so nothing touches the real ~/Library.
- launchctl is replaced by a fake script that only logs its arguments.
- Most tests use a small fake source tree (fake MANIFEST + dummy files), so they
  do not depend on the real companion code, and the self-check is replaced via
  the test-only SPONSOR_SKIP_SELFCHECK_CMD variable.

Run: cd backend && .venv/bin/python -m pytest ../safari/tests/test_install_scripts.py
"""

import os
import plistlib
import shutil
import stat
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

SAFARI_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = SAFARI_DIR.parent
LABEL = "io.github.kelianschulz.sponsor-skip.safari"

FAKE_MANIFEST = """\
# Fake payload for tests
safari/sponsor_skip_safari.py
safari/install.sh
safari/uninstall.sh
safari/MANIFEST
safari/VERSION

backend/fake_module.py   # trailing comment is ignored
extension/content.js
"""


def make_executable(path):
    # Add the exec bits (like "chmod +x") on top of the existing mode.
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


@pytest.fixture
def fake_source(tmp_path):
    """A minimal repo-like tree containing the real scripts and dummy payload files."""
    source_root = tmp_path / "source"
    (source_root / "safari").mkdir(parents=True)
    (source_root / "backend").mkdir()
    (source_root / "extension").mkdir()

    for script_name in ["install.sh", "uninstall.sh", "build_release.sh"]:
        # copy2 keeps the file mode, so the scripts stay executable.
        shutil.copy2(SAFARI_DIR / script_name, source_root / "safari" / script_name)

    (source_root / "safari" / "MANIFEST").write_text(FAKE_MANIFEST)
    (source_root / "safari" / "VERSION").write_text("9.8.7\n")
    (source_root / "safari" / "sponsor_skip_safari.py").write_text("print('fake companion')\n")
    (source_root / "backend" / "fake_module.py").write_text("VALUE = 1\n")
    (source_root / "extension" / "content.js").write_text("// fake\n")
    (source_root / "LICENSE").write_text("Fake license\n")
    return source_root


@pytest.fixture
def sandbox(tmp_path):
    """Fake HOME plus a fake launchctl that records every call."""
    home = tmp_path / "home"
    home.mkdir()
    launchctl_log = tmp_path / "launchctl.log"
    fake_launchctl = tmp_path / "fake_launchctl.sh"
    # "$*" joins all arguments with spaces; one line per call.
    fake_launchctl.write_text(f'#!/bin/bash\necho "$*" >> "{launchctl_log}"\nexit 0\n')
    make_executable(fake_launchctl)

    env = dict(os.environ)
    env["HOME"] = str(home)
    env["SPONSOR_SKIP_ALLOW_NON_DARWIN"] = "1"
    env["SPONSOR_SKIP_LAUNCHCTL"] = str(fake_launchctl)
    env["SPONSOR_SKIP_PYTHON"] = sys.executable
    env["SPONSOR_SKIP_SELFCHECK_CMD"] = "exit 0"
    env.pop("SPONSOR_SKIP_DIST_DIR", None)

    install_dir = home / "Library" / "Application Support" / "sponsor-skip-safari"
    return {
        "home": home,
        "env": env,
        "launchctl_log": launchctl_log,
        "install_dir": install_dir,
        "plist_path": home / "Library" / "LaunchAgents" / (LABEL + ".plist"),
        "log_dir": home / "Library" / "Logs" / "sponsor-skip",
    }


def run_script(script_path, env):
    return subprocess.run(
        ["bash", str(script_path)],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )


def launchctl_calls(sandbox):
    if not sandbox["launchctl_log"].exists():
        return []
    return sandbox["launchctl_log"].read_text().splitlines()


def assert_success(result):
    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"


# --- install.sh ----------------------------------------------------------------


def test_install_copies_manifest_files_and_creates_venv(fake_source, sandbox):
    result = run_script(fake_source / "safari" / "install.sh", sandbox["env"])
    assert_success(result)

    app_dir = sandbox["install_dir"] / "app"
    expected_files = [
        "safari/sponsor_skip_safari.py",
        "safari/install.sh",
        "safari/uninstall.sh",
        "safari/MANIFEST",
        "safari/VERSION",
        "backend/fake_module.py",
        "extension/content.js",
    ]
    for relative_path in expected_files:
        assert (app_dir / relative_path).is_file(), relative_path

    # build_release.sh is not in the fake MANIFEST, so it must not be copied.
    assert not (app_dir / "safari" / "build_release.sh").exists()
    # The uninstaller must stay runnable from the install folder.
    assert os.access(app_dir / "safari" / "uninstall.sh", os.X_OK)
    # Staging folder is cleaned up.
    assert not (sandbox["install_dir"] / "app.new").exists()

    venv_python = sandbox["install_dir"] / "venv" / "bin" / "python"
    assert venv_python.exists()
    version_check = subprocess.run([str(venv_python), "-c", "import sys; print(sys.prefix)"],
                                   capture_output=True, text=True)
    assert version_check.returncode == 0
    assert sandbox["log_dir"].is_dir()


def test_install_writes_correct_plist(fake_source, sandbox):
    assert_success(run_script(fake_source / "safari" / "install.sh", sandbox["env"]))

    with open(sandbox["plist_path"], "rb") as plist_file:
        plist = plistlib.load(plist_file)

    install_dir = str(sandbox["install_dir"])
    log_dir = str(sandbox["log_dir"])
    assert plist["Label"] == LABEL
    assert plist["ProgramArguments"] == [
        install_dir + "/venv/bin/python",
        install_dir + "/app/safari/sponsor_skip_safari.py",
        "--daemon",
        "--data-dir",
        install_dir,
        "--log-dir",
        log_dir,
    ]
    assert plist["RunAtLoad"] is True
    assert plist["KeepAlive"] == {"SuccessfulExit": False}
    assert plist["ThrottleInterval"] == 10
    assert plist["StandardOutPath"] == log_dir + "/launchd.log"
    assert plist["StandardErrorPath"] == log_dir + "/launchd.log"
    assert plist["WorkingDirectory"] == install_dir
    assert plist["EnvironmentVariables"] == {
        "PYTHONUNBUFFERED": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }


def test_install_calls_bootout_then_bootstrap(fake_source, sandbox):
    assert_success(run_script(fake_source / "safari" / "install.sh", sandbox["env"]))

    uid = os.getuid()
    assert launchctl_calls(sandbox) == [
        f"bootout gui/{uid}/{LABEL}",
        f"bootstrap gui/{uid} {sandbox['plist_path']}",
    ]


def test_install_twice_is_idempotent_and_removes_stale_files(fake_source, sandbox):
    assert_success(run_script(fake_source / "safari" / "install.sh", sandbox["env"]))
    stale_file = sandbox["install_dir"] / "app" / "backend" / "removed_in_new_version.py"
    stale_file.write_text("old\n")
    venv_python = sandbox["install_dir"] / "venv" / "bin" / "python"
    venv_python_mtime = venv_python.lstat().st_mtime

    second = run_script(fake_source / "safari" / "install.sh", sandbox["env"])
    assert_success(second)

    assert not stale_file.exists()
    assert "Using existing venv" in second.stdout
    assert venv_python.lstat().st_mtime == venv_python_mtime
    assert sandbox["plist_path"].is_file()
    assert len(launchctl_calls(sandbox)) == 4


def test_install_aborts_without_plist_when_selfcheck_fails(fake_source, sandbox):
    env = dict(sandbox["env"])
    env["SPONSOR_SKIP_SELFCHECK_CMD"] = "exit 3"

    result = run_script(fake_source / "safari" / "install.sh", env)

    assert result.returncode != 0
    assert "Self-check failed" in result.stderr
    assert not sandbox["plist_path"].exists()
    assert launchctl_calls(sandbox) == []
    # The new payload is not swapped in after a failed check.
    assert not (sandbox["install_dir"] / "app").exists()
    assert not (sandbox["install_dir"] / "app.new").exists()


def test_install_fails_clearly_when_manifest_file_missing(fake_source, sandbox):
    (fake_source / "extension" / "content.js").unlink()

    result = run_script(fake_source / "safari" / "install.sh", sandbox["env"])

    assert result.returncode != 0
    assert "extension/content.js" in result.stderr
    assert not sandbox["plist_path"].exists()


def test_install_real_selfcheck(sandbox):
    """Runs the real installer with the real MANIFEST and `--check --no-safari`.

    Must fail (not skip) when a payload file is missing or the check breaks.
    """
    env = dict(sandbox["env"])
    del env["SPONSOR_SKIP_SELFCHECK_CMD"]

    result = run_script(SAFARI_DIR / "install.sh", env)

    assert_success(result)
    assert sandbox["plist_path"].is_file()


# --- uninstall.sh --------------------------------------------------------------


def test_uninstall_removes_everything(fake_source, sandbox):
    assert_success(run_script(fake_source / "safari" / "install.sh", sandbox["env"]))
    assert sandbox["install_dir"].is_dir()
    # Something unrelated next to our folders must survive.
    unrelated_log_dir = sandbox["home"] / "Library" / "Logs" / "other-app"
    unrelated_log_dir.mkdir()

    # Run the uninstaller from inside the install folder, like a user would.
    installed_uninstaller = sandbox["install_dir"] / "app" / "safari" / "uninstall.sh"
    result = run_script(installed_uninstaller, sandbox["env"])
    assert_success(result)

    assert not sandbox["install_dir"].exists()
    assert not sandbox["plist_path"].exists()
    assert not sandbox["log_dir"].exists()
    assert unrelated_log_dir.is_dir()
    assert launchctl_calls(sandbox)[-1] == f"bootout gui/{os.getuid()}/{LABEL}"
    assert "Removed:" in result.stdout


def test_uninstall_on_empty_home_succeeds(fake_source, sandbox):
    result = run_script(fake_source / "safari" / "uninstall.sh", sandbox["env"])

    assert_success(result)
    assert "Not present:" in result.stdout
    assert launchctl_calls(sandbox) == [f"bootout gui/{os.getuid()}/{LABEL}"]


# --- build_release.sh ----------------------------------------------------------


def test_build_release_zip_contents_and_exec_bits(fake_source, sandbox, tmp_path):
    dist_dir = tmp_path / "dist_out"
    env = dict(sandbox["env"])
    env["SPONSOR_SKIP_DIST_DIR"] = str(dist_dir)

    result = run_script(fake_source / "safari" / "build_release.sh", env)
    assert_success(result)

    zip_path = dist_dir / "sponsor-skip-safari-9.8.7.zip"
    assert zip_path.is_file()
    assert str(zip_path) in result.stdout
    assert "SHA256:" in result.stdout

    top = "sponsor-skip-safari-9.8.7/"
    with zipfile.ZipFile(zip_path) as archive:
        file_names = set()
        for info in archive.infolist():
            assert info.filename.startswith(top), info.filename
            if not info.is_dir():
                file_names.add(info.filename)
        # Unix permissions live in the upper 16 bits of external_attr.
        install_mode = archive.getinfo(top + "safari/install.sh").external_attr >> 16
        uninstall_mode = archive.getinfo(top + "safari/uninstall.sh").external_attr >> 16
        readme_text = archive.read(top + "README-SAFARI.txt").decode("utf-8")

    expected = set()
    for relative_path in [
        "safari/sponsor_skip_safari.py",
        "safari/install.sh",
        "safari/uninstall.sh",
        "safari/MANIFEST",
        "safari/VERSION",
        "backend/fake_module.py",
        "extension/content.js",
        "LICENSE",
        "README-SAFARI.txt",
    ]:
        expected.add(top + relative_path)
    assert file_names == expected

    assert install_mode & stat.S_IXUSR
    assert uninstall_mode & stat.S_IXUSR
    assert "./safari/install.sh" in readme_text
    assert "JavaScript von Apple-Events erlauben" in readme_text


def read_manifest_paths() -> list:
    paths = []
    for raw_line in (SAFARI_DIR / "MANIFEST").read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if line:
            paths.append(line)
    return paths


def test_manifest_files_exist_and_cover_detector_imports():
    import ast

    repo_root = SAFARI_DIR.parent
    manifest_paths = read_manifest_paths()
    for relative_path in manifest_paths:
        assert (repo_root / relative_path).is_file(), relative_path

    # Follow the backend imports of the detector and the companion; every local
    # module they need must be shipped, or the installed copy cannot start.
    to_visit = ["backend/json_store_detector.py", "backend/cache.py"]
    seen = set()
    while to_visit:
        relative_path = to_visit.pop()
        if relative_path in seen:
            continue
        seen.add(relative_path)
        assert relative_path in manifest_paths, relative_path + " is imported but missing from MANIFEST"
        tree = ast.parse((repo_root / relative_path).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                for alias in node.names:
                    names.append(alias.name)
            elif isinstance(node, ast.ImportFrom) and node.module:
                names.append(node.module)
            for name in names:
                candidate = "backend/" + name.split(".")[0] + ".py"
                if (repo_root / candidate).is_file():
                    to_visit.append(candidate)


def test_install_and_uninstall_leave_home_empty(sandbox):
    """Real MANIFEST, real self-check: after uninstall no file may remain in HOME."""
    env = dict(sandbox["env"])
    del env["SPONSOR_SKIP_SELFCHECK_CMD"]
    # Apple's Python is the one that writes caches into ~/Library/Caches, so use
    # it when it is a real interpreter (Command Line Tools installed).
    apple_python = Path("/usr/bin/python3")
    has_tools = subprocess.run(["/usr/bin/xcode-select", "-p"], capture_output=True).returncode == 0
    if apple_python.exists() and has_tools:
        env["SPONSOR_SKIP_PYTHON"] = str(apple_python)
    assert_success(run_script(SAFARI_DIR / "install.sh", env))
    assert_success(run_script(SAFARI_DIR / "uninstall.sh", env))
    home = Path(env["HOME"])
    leftovers = []
    for path in home.rglob("*"):
        if path.is_file():
            leftovers.append(str(path.relative_to(home)))
    assert leftovers == []
