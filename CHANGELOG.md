# Changelog

## [1.0.0] - 2026-11-30
### Added
- Initial public research reproducibility release (`https://github.com/Ibr1hem/apia-slm`, clean publication history distinct from internal development history).
- Frozen Tier 600 acquisition (`48` tasks) and held-out evaluation (`600` tasks: `520` supported, `80` control, seed `20261129`) datasets and fixtures (`runs/phase8_heldout/benchmark/`).
- Complete Phase 8 `E1`–`E8` summary JSONs and Phase 9 audited statistical, reliability, resource, lifecycle, and break-even tables (`runs/phase9_package/`).
- 18 programmatically generated figures in SVG, PDF, and PNG formats (`runs/phase9_package/figures/`).
- `README.md`, `REPRODUCIBILITY.md`, `CITATION.cff`, `LICENSE` (MIT code / CC-BY-4.0 data & docs), and GitHub Actions offline CI workflow.

### Research Provenance (Internal Development Revisions)
- `476bcd0a`: Phase 7 architecture freeze and Tier 600 protocol approval.
- `f5b3dfc`, `528c505`, `7ed66f8`: Phase 8 Tier 600 benchmark generation and `E1`–`E3` execution.
- `e3085b2`: `ProceduralMemoryStore.save_skill` version-increment fix during `E5` online acquisition; `E5` completion, `E6`–`E8` execution.
- `6c3a959`, `4584ae3`: Phase 9 statistical audit (`cluster_bootstrap_ci` primary non-inferiority validation), export, figures, and checksums.
