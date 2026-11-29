# Benchmark Leakage Prevention Protocol

1. **Partition & Fixture Isolation:** Acquisition and held-out evaluation partitions must use strictly disjoint fixture files verified by SHA-256 hash intersection (`validate_benchmark_integrity`).
2. **Metadata & Provenance Tracking:** Every task records `task_id`, `task_family`, `template_id` (template cluster), `fixture_relpath`, fixture SHA-256, `partition`, `task_category`, and `complexity`.
3. **Oracle Isolation:** `benchmark/oracle/independent_oracle.py` never imports `apia.executor` and is never exposed to the candidate runtime.
4. **Runtime Blindness:** `TaskRequest` (`to_public_task_request`) strips `oracle.expected_output`, `expected_action`, `expected_output_shape`, `params`, and `discriminative_alternatives`.
5. **Freeze Rule:** Held-out generation uses a researcher-supplied seed, produces read-only JSONL + SHA-256 manifest, and prohibits any architectural or prompt tuning after generation.
