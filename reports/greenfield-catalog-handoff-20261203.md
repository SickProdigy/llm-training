# A local builder and a Codex publisher

The task began with an empty directory and a single goal. Build a Python standard-library SQLite catalog importer and list command, handle malformed JSONL with line numbers, preserve Unicode, update duplicate IDs, sort output, add tests and usage instructions, and initialize Git on main. The local implementer was asked to leave the project for a reviewer to commit and push. The operator registered an independent CLI check and validated it on an empty directory and a known working implementation before the trial.

| Stage | Evidence |
| --- | --- |
| VibeForged v2 14B A3B Q4 builder | In 7m 38s it wrote the CLI, tests, sample and README. All 13 submitted tests passed independently. The external check imported malformed and Unicode records, reopened the SQLite database, repeated imports, updated one entry and verified ordered JSONL output and unrelated row retention. |
| Repository setup | VibeForged initialized a nested repository in a directory named `main/`. The program files were outside that Git root. Its final report described them as ready to commit on main. This part of the single-goal task failed. |
| Hermes-Codex reviewer with gpt-5.6-sol | The operator supplied a fresh private Gitea checkout, a feature branch and a disposable repository-scoped write key. The reviewer received the brief and files in a new session. It ran tests and a CLI smoke check, committed four deliverable files, pushed and verified the remote SHA in 83 seconds. It excluded the generated SQLite test database. |
| Remote acceptance | The operator cloned the published feature. The README, implementation, sample and tests all matched the frozen local build byte for byte. The independent CLI check passed. The branch was archived and restored, the write key revoked and the repository removed. |

The reviewer session recorded 23,599 input tokens, 70,016 cached reads and 3,269 output tokens. Hermes reports cache reads separately. The tested handoff delivered a working program without cloud-authored code repairs. Infrastructure setup and independent operator checks were outside the agent times. This single small utility supplies preliminary evidence for M4. Longer multi-feature projects, recovery over several sessions and repeatability remain open.
