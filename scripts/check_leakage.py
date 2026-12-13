"""The leak gate. Run in CI, and it must fail loudly rather than pass quietly.

A security test that is skipped reports the same green as one that passed, and
a test file that stops being collected — renamed, moved, or made to error on
import — reports nothing at all. Both have to be failures here, because the
whole claim of the project is that these tests ran.
"""

from __future__ import annotations

import pytest

# Every file whose job is to prove the policy holds. Adding one here is what
# puts it in the gate; the gate does not go looking for them by name pattern,
# so a renamed file fails rather than silently dropping out.
SECURITY_TESTS = [
    "tests/integration/test_corpus_leakage.py",
    "tests/integration/test_rls_leakage.py",
]

MINIMUM_TESTS = 10


class SecurityCheck:
    def __init__(self) -> None:
        self.passed = 0
        self.skipped: list[str] = []
        self.failed: list[str] = []

    def pytest_runtest_logreport(self, report) -> None:
        if report.skipped:
            self.skipped.append(report.nodeid)
        elif report.when == "call" and report.passed:
            self.passed += 1
        elif report.failed:
            self.failed.append(report.nodeid)


def main() -> int:
    check = SecurityCheck()
    status = pytest.main([*SECURITY_TESTS, "-q"], plugins=[check])

    problems = []
    if status != 0:
        problems.append(f"pytest exited {status}")
    if check.skipped:
        problems.append(f"skipped: {', '.join(check.skipped)}")
    if check.passed < MINIMUM_TESTS:
        problems.append(
            f"only {check.passed} security tests ran, expected at least {MINIMUM_TESTS}; "
            "a file may have been renamed or stopped being collected"
        )

    if problems:
        print()
        print("LEAK GATE FAILED. These tests must run and pass:")
        for problem in problems:
            print(f"  - {problem}")
        return 1

    print(f"\nleak gate: {check.passed} security tests ran, all passed, none skipped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
