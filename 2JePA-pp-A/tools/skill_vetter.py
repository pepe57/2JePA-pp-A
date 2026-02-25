# tools/skill_vetter.py
import argparse
import os
import re
import json
from typing import Dict

DANGEROUS_PATTERNS = [
    r"rm\s+-rf", r"curl\s+http", r"wget\s+http", r"ssh\s+", r"nc\s+", r"bash\s+-i", r"chmod\s+777"
]

def scan_file(path: str) -> Dict[str,Any]:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()
    findings = []
    for p in DANGEROUS_PATTERNS:
        if re.search(p, text):
            findings.append({"pattern": p, "snippet": text[max(0, text.find(p)-40):text.find(p)+40]})
    return {"path": path, "findings": findings}

def vet_skill_folder(folder: str) -> Dict[str,Any]:
    report = {"folder": folder, "files": []}
    for root, _, files in os.walk(folder):
        for fn in files:
            if fn.endswith((".py", ".sh", ".md", ".yaml", ".yml")):
                path = os.path.join(root, fn)
                report["files"].append(scan_file(path))
    report["safe"] = all(len(f["findings"])==0 for f in report["files"])
    return report

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", help="Path to skill folder to vet")
    parser.add_argument("--out", help="JSON output path", default="vet_report.json")
    args = parser.parse_args()
    report = vet_skill_folder(args.folder)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Vetting complete. Safe: {report['safe']}. Report saved to {args.out}")

if __name__ == "__main__":
    main()
