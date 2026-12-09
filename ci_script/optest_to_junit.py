#!/usr/bin/env python3
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT
"""Convert this CI job's optest results into a JUnit report."""

import json
import os
import re
import sys
from collections import Counter
from pathlib import Path
from xml.etree.ElementTree import Element, ElementTree, SubElement, indent


RESULTS_ROOT = Path("/op_test_output/deepgemm")
LOG_ROOT = Path("/op_test_log/deepgemm")
ANSI_ESCAPE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
INVALID_XML = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ufffe\uffff]")


def log_excerpt(log_dir, relative_path):
    if not relative_path:
        return "No log path in optest results."
    log_file = (log_dir / relative_path).resolve()
    if not log_file.is_relative_to(log_dir.resolve()):
        return "Log path is outside the optest run directory."
    try:
        lines = log_file.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        return f"Could not read optest log: {exc}"
    if len(lines) > 2000:
        lines = lines[-200:]
    return INVALID_XML.sub("", ANSI_ESCAPE.sub("", "\n".join(lines)))


def add_results(suite, data, log_dir):
    performance = data.get("per", {})
    accuracy = data.get("acc", {})

    for test in performance.get("tests", []):
        name = test["name"]
        case = SubElement(suite, "testcase", classname="deepgemm.performance", name=name)
        if test.get("duration_s") is not None:
            case.set("time", str(test["duration_s"]))
        if test.get("status") == "FAIL":
            failure = SubElement(case, "failure", message="Performance test failed")
            failure.text = log_excerpt(log_dir, test.get("log"))
        elif test.get("status") in {"SKIP", "SKIPPED"}:
            SubElement(case, "skipped")

    for row in accuracy.get("rows", []):
        name = row["name"]
        passed = row.get("passed", 0)
        failed = row.get("failed", 0)
        skipped = row.get("skipped", 0)
        case = SubElement(suite, "testcase", classname="deepgemm.accuracy", name=name)
        if row.get("duration_s") is not None:
            case.set("time", str(row["duration_s"]))
        if failed:
            failure = SubElement(case, "failure", message=f"{failed} failed, {passed} passed, {skipped} skipped")
            failure.text = log_excerpt(log_dir, f"acc/{name}.log")
        elif skipped and not passed:
            SubElement(case, "skipped", message=f"{skipped} skipped")

    for kind, section in (("performance", performance), ("accuracy", accuracy)):
        failures = section.get("summary", {}).get("failed", 0)
        if failures and not suite.findall(f"./testcase[@classname='deepgemm.{kind}']/failure"):
            case = SubElement(suite, "testcase", classname=f"deepgemm.{kind}", name="optest_summary")
            SubElement(case, "failure", message=f"optest reported {failures} failures without failing case details")

    if not len(suite) or all(case.find("skipped") is not None for case in suite):
        raise ValueError("optest ran no performance or accuracy cases")


def main():
    workspace, ci_name = sys.argv[1:]
    branch = os.environ["CI_TEST_BRANCH"]
    suite = Element("testsuite", name=ci_name)
    try:
        results_file = max(RESULTS_ROOT.glob(f"{branch}_*/.optest-results.json"), default=None)
        if results_file is None:
            raise ValueError(f"No optest results found for {branch} under {RESULTS_ROOT}")
        data = json.loads(results_file.read_text(encoding="utf-8"))
        add_results(suite, data, LOG_ROOT / results_file.parent.name)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        case = SubElement(suite, "testcase", classname="deepgemm.optest", name="report")
        SubElement(case, "error", message=INVALID_XML.sub("", str(exc)))
        print(f"optest report error: {exc}", file=sys.stderr)

    outcomes = Counter(child.tag for case in suite for child in case)
    suite.attrib.update(
        tests=str(len(suite)), failures=str(outcomes["failure"]),
        errors=str(outcomes["error"]), skipped=str(outcomes["skipped"]),
    )
    indent(suite)
    report = Path(workspace) / "op_test/ci_tests" / f"{ci_name}_deepgemm_performance_output.xml"
    report.parent.mkdir(parents=True, exist_ok=True)
    ElementTree(suite).write(report, encoding="utf-8", xml_declaration=True)
    print(f"JUnit report written to {report}")

    return int(bool(outcomes["failure"] or outcomes["error"]))


if __name__ == "__main__":
    sys.exit(main())
