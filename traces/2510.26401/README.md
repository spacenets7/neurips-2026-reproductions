---
tags:
  - format:agent-traces
  - agent-trace
  - lor
  - neurips-2026-repro
---

# R-MOGP Table 2 reproduction trace

This dataset records the Lor task for the reproduction of [R-MOGP Table 2](https://arxiv.org/abs/2510.26401).
The native Lor task export contained the structured trace used as the source.

`trace.jsonl` contains 98 events in export order, including 10 user and
assistant messages and 44 tool calls with their matching results.
IDs were pseudonymized, and personal information and cloud infrastructure identifiers were
redacted. Duplicate shell command text and machine-specific runtime fields were omitted
from the runtime metadata. The original native export is held privately.

`verification.json` records the checksum and event totals for the staged JSONL.
