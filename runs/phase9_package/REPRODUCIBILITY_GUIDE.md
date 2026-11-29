# Phase 9 Reproducibility Guide

## 1. Repository & Environment
- Python `3.13.15` (`.venv`), Ollama `0.40.19`, seed `20261129` (benchmark), inference seed `42`, `temperature=0`, `num_ctx=4096`, `think=false`.
- Environment & dependency lockfiles: `runs/phase9_package/reproducibility/environment_report.json` and `requirements_freeze.txt`.

## 2. Reproducing Phase 9 Audits, Tables, Figures, and Checksums (Read-Only on Phase 8 Raw Data)
```powershell
.venv\Scripts\python.exe -m analysis.phase9.audit_and_export
.venv\Scripts\python.exe -m analysis.phase9.generate_figures
.venv\Scripts\python.exe -m analysis.phase9.generate_docs_and_package
.venv\Scripts\pytest.exe -q tests/test_phase9_package.py
```

## 3. Verifying Integrity Checksums
```powershell
.venv\Scripts\python.exe -c "import hashlib, pathlib; root=pathlib.Path('runs/phase9_package'); lines=[l.strip().split('  ',1) for l in (root/'CHECKSUMS.sha256').read_text().splitlines() if l.strip()]; assert all(hashlib.sha256((root/p).read_bytes()).hexdigest()==h for h,p in lines); print('ALL CHECKSUMS OK:', len(lines))"
```
