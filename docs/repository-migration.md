# Repository migration and publication review

The canonical repository is [sickprodigy/llm-training](https://github.com/SickProdigy/llm-training). The full148-commit history through `2e8adb059761ffa98a3603ed179f94e6ca36f77d` is retained unchanged as ancestry; migration documentation adds a new commit. No historical commits were rewritten or squashed.

The scope is reusable local-model training and evaluation. Hermes remains an evaluated client, and its historical results keep their original scope. Legacy Python package/CLI names and the existing workspace location are retained for compatibility with qualified environments, checkpoints and recorded paths.

The existing roadmap issues remain on the original private forge; Git mirroring does not copy issues. Public readers can use the [SickGaming assistant roadmap](https://github.com/SickProdigy/llm-training/blob/main/docs/sickgaming-assistant-roadmap.md) for the workstreams. Historical machine-readable evidence retains its original provenance.

## Publication review

All545unique reachable file blobs across148commits were screened. No confirmed credentials, tracked model weights/checkpoints, `.env` files or private training datasets were found. Gitleaks8.30.1 reported13generic matches; manual review identified artifact hashes, Git blob hashes and a model resource identifier, rather than credentials. An apparent internal-IP match was a CUDA dependency version.

The history does contain machine-specific filesystem paths and private test-repository identifiers. Making the complete history public would expose those operational details, even if current files were later edited. The audit is evidence rather than a guarantee that every possible sensitive value is absent. Raw data, model artifacts and private captures remain excluded by `.gitignore`.

Repository visibility is unchanged by this migration. The model-testing goal remains paused; no training, inference tests or production changes are part of this documentation push.
