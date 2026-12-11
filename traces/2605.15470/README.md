---
tags:
  - format:agent-traces
  - agent-trace
  - lor
  - neurips-2026-repro
---

# Njord Table 11 reproduction trace

This dataset records the Lor task for the reproduction of [Njord Table 11](https://arxiv.org/abs/2605.15470).
The native Lor task export contained the structured trace used as the source.

`trace.jsonl` contains 117 events in export order, including 23 user and
assistant messages and 47 tool calls with their matching results.
IDs were pseudonymized, and personal information and cloud infrastructure identifiers were
redacted. Duplicate shell command text and machine-specific runtime fields were omitted
from the runtime metadata. The original native export is held privately.

`verification.json` records the checksum and event totals for the staged JSONL.
