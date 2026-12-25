import json
import os
import shutil
import subprocess
import sys
import tempfile
import venv
from pathlib import Path
import xml.etree.ElementTree as ET

root = Path(__file__).resolve().parents[2]
work = Path(
    tempfile.mkdtemp(prefix="benchguard-ci-", dir=os.environ.get("RUNNER_TEMP"))
)
report = Path(os.environ.get("BENCHGUARD_REPORT", str(work / "results.xml"))).resolve()
report.parent.mkdir(parents=True, exist_ok=True)
env = os.environ.copy()
env.pop("PYTHONPATH", None)
env.pop("PYTHONHOME", None)
env.pop("PYTHONOPTIMIZE", None)

coverage_enabled = os.environ.get("BENCHGUARD_COVERAGE") == "1"
coverage_report = Path(
    os.environ.get("BENCHGUARD_COVERAGE_REPORT", str(work / "coverage.json"))
).resolve()


def run(*args, cwd=work):
    subprocess.run([str(a) for a in args], cwd=cwd, env=env, check=True)


run(
    sys.executable,
    "-m",
    "pip",
    "wheel",
    "--no-deps",
    "--wheel-dir",
    work / "dist",
    root,
)
wheels = list((work / "dist").glob("*.whl"))
assert len(wheels) == 1
venv.EnvBuilder(with_pip=True).create(work / "venv")
python = work / "venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
run(python, "-m", "pip", "install", "-r", root / "requirements-ci.txt", wheels[0])
if coverage_enabled:
    run(python, "-m", "pip", "install", "coverage==7.10.7")

run(python, "-m", "pip", "check")
shutil.copytree(
    root / "tests",
    work / "tests",
    ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"),
)
run(
    python,
    "-c",
    "import benchguard,sys; from pathlib import Path; assert Path(benchguard.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()); print(benchguard.__file__)",
)
pytest_args = ("tests", "-q", f"--junitxml={report}")

if coverage_enabled:
    coverage_report.parent.mkdir(parents=True, exist_ok=True)
    run(
        python,
        "-m",
        "coverage",
        "run",
        "--branch",
        "--source=benchguard",
        "-m",
        "pytest",
        *pytest_args,
    )
    run(python, "-m", "coverage", "report", "-m")
    run(python, "-m", "coverage", "json", "-o", coverage_report)
    run(
        python,
        "-m",
        "coverage",
        "xml",
        "-o",
        coverage_report.with_suffix(".xml"),
    )
else:
    run(python, "-m", "pytest", *pytest_args)
cases = list(ET.parse(report).iter("testcase"))
if len(cases) < 212:
    raise RuntimeError(f"Test count regression: {len(cases)}")
if any(
    c.find(tag) is not None for c in cases for tag in ("failure", "error", "skipped")
):
    raise RuntimeError("Unexpected failed, errored or skipped tests")

if coverage_enabled:
    totals = json.loads(coverage_report.read_text(encoding="utf-8"))["totals"]

    metrics = {
        "line": (
            totals["covered_lines"],
            totals["num_statements"],
            96,
        ),
        "branch": (
            totals["covered_branches"],
            totals["num_branches"],
            95,
        ),
        "combined": (
            totals["covered_lines"] + totals["covered_branches"],
            totals["num_statements"] + totals["num_branches"],
            96,
        ),
    }

    failures = []
    for name, (covered, total, minimum) in metrics.items():
        if total <= 0:
            raise RuntimeError(f"Invalid coverage denominator: {name}")
        actual = 100 * covered / total
        print(f"{name.upper()}_COVERAGE={actual:.4f}% minimum={minimum}%")
        if 100 * covered < minimum * total:
            failures.append(name)

    if failures:
        raise RuntimeError(f"Coverage regression: {failures}")

    print("COVERAGE_GATE=PASS")
print(f"WHEEL_TESTS=PASS count={len(cases)}")
