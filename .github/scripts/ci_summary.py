"""Turn the pytest JUnit XML and the coverage XML into a Markdown summary for GitHub Actions.

Usage: python .github/scripts/ci_summary.py test-results.xml coverage.xml
"""
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


def test_counts(junit_path):
    """Return (tests, failures, errors, skipped, seconds) summed over all test suites."""
    root = ET.parse(junit_path).getroot()
    suites = [root] if root.tag == "testsuite" else root.findall("testsuite")
    keys = ("tests", "failures", "errors", "skipped")
    totals = {k: sum(int(s.get(k, 0)) for s in suites) for k in keys}
    seconds = sum(float(s.get("time", 0)) for s in suites)
    return totals["tests"], totals["failures"], totals["errors"], totals["skipped"], seconds


def coverage_rows(coverage_path):
    """Return the total line coverage and one (file, coverage) row per module in src/."""
    root = ET.parse(coverage_path).getroot()
    total = float(root.get("line-rate", 0)) * 100
    rows = []
    for cls in root.iter("class"):
        name = cls.get("filename", "")
        rows.append((name if name.startswith("src/") else f"src/{name}", float(cls.get("line-rate", 0)) * 100))
    return total, sorted(rows)


def main(junit_path, coverage_path):
    """Print the summary; missing files are reported instead of failing the step."""
    print("## Unit tests\n")
    if Path(junit_path).exists():
        tests, failures, errors, skipped, seconds = test_counts(junit_path)
        passed = tests - failures - errors - skipped
        status = "✅ all passed" if failures + errors == 0 else "❌ failures"
        print("| Status | Passed | Failed | Errors | Skipped | Time |")
        print("|---|---|---|---|---|---|")
        print(f"| {status} | {passed} | {failures} | {errors} | {skipped} | {seconds:.0f} s |\n")
    else:
        print("No test results were written.\n")
    if Path(coverage_path).exists():
        total, rows = coverage_rows(coverage_path)
        print(f"## Coverage of `src/`: {total:.0f}% of lines\n")
        print("<details><summary>Per module</summary>\n")
        print("| Module | Lines covered |")
        print("|---|---|")
        for name, rate in rows:
            print(f"| `{name}` | {rate:.0f}% |")
        print("\n</details>")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
