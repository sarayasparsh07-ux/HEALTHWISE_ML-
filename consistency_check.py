"""
Cross-document consistency check.

Every reader-facing document must quote the current build's headline figures,
and any figure from the superseded single-split headline must appear only
where the surrounding text says it is the single split. Figures are read from
results/results.json, never typed here.

    python consistency_check.py          -> prints findings, exit code 1 if any
Used by validate_submission.py.
"""
import json
import re
import sys

import nbformat

QUALIFIERS = ("single", "split", "held-out", "held out", "240", "earlier", "previous",
              "lab-template", "favourable", "supplementary", "one test", "one 80/20",
              "oracle", "optimistic", "perfect tier")
# Figures that belonged to the superseded single-split headline / memo
STALE = ["75.1%", "$1,535", "94.6%", "14,377", "0.919", "$816"]


def _pdf(path):
    from pypdf import PdfReader
    return "\n".join(p.extract_text() or "" for p in PdfReader(path).pages)


def _nb_markdown(path):
    nb = nbformat.read(path, as_version=4)
    return "\n".join(c.source for c in nb.cells if c.cell_type == "markdown")


def run(root="."):
    R = json.load(open(f"{root}/results/results.json"))
    rc = R["repeated_cv"]["final"]
    hA = rc["A_analytical"]["vs_flat"]["Two-stage, hard routing"]
    rec = R["model_A_vs_B"]["recommendation"]["recommended_model"]
    hR = rc[rec]["vs_flat"]["Two-stage, hard routing"]
    cov = f"{R['prediction_interval']['observed_coverage_pct']:.1f}%"
    head = {f"{hA['improvement_pct_point']:.1f}%", f"{hR['improvement_pct_point']:.1f}%",
            f"{hR['improvement_pct_point']:.0f}%"}
    changelog = open(f"{root}/CHANGELOG.md").read().split("## Revision 2")[0]
    docs = {
        "README.md": open(f"{root}/README.md").read(),
        "CHANGELOG.md (current revision)": changelog,
        "Notebook (markdown)": _nb_markdown(f"{root}/HealthWise_SparshSaraya_AM26DXB016.ipynb"),
        "Final report": _pdf(f"{root}/reports/HealthWise_Final_Report.pdf"),
        "Executive brief": _pdf(f"{root}/reports/HealthWise_Executive_Brief.pdf"),
        "Model card": _pdf(f"{root}/reports/HealthWise_Model_Card.pdf"),
    }
    need_cov = {"README.md", "Final report", "Executive brief", "Model card"}
    findings, summary = [], {}
    for name, txt in docs.items():
        flat = re.sub(r"\s+", " ", txt)
        has_head = any(h in flat for h in head)
        if not has_head:
            findings.append(f"{name}: current headline ({' or '.join(sorted(head))}) not found")
        if name in need_cov and cov not in flat:
            findings.append(f"{name}: interval coverage {cov} not found")
        unq = 0
        for tok in STALE:
            for m in re.finditer(re.escape(tok), flat):
                ctx = flat[max(0, m.start() - 450): m.end() + 250].lower()
                if not any(q in ctx for q in QUALIFIERS):
                    unq += 1
                    findings.append(f"{name}: '{tok}' without a single-split qualifier: "
                                    f"…{flat[max(0, m.start() - 120): m.end() + 60]}…")
        # The recommended model must be named, and Model B must never be described as
        # more accurate than (or as accurate as) Model A: Model A's MAE is lower.
        rec_ok = rec != "B_restricted" or "Model B" in flat
        if not rec_ok:
            findings.append(f"{name}: recommended Model B not named")
        for banned in ("equally accurate", "as accurate as Model A", "more accurate than Model A"):
            if banned in flat:
                findings.append(f"{name}: misleading phrase '{banned}'")
        summary[name] = {"headline_present": has_head, "unqualified_stale": unq,
                         "recommended_model_named": rec_ok}
    return findings, summary


if __name__ == "__main__":
    f, s = run()
    for k, v in s.items():
        print(f"{k:34} headline {'yes' if v['headline_present'] else 'NO '}  "
              f"unqualified stale figures {v['unqualified_stale']}")
    for x in f:
        print(" -", x[:400])
    sys.exit(1 if f else 0)
