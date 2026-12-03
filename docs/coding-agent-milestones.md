# Local coding-agent milestones

Updated December 3, 2026. This is the owner-defined main target for llama.cpp and llm-training: a locally served agent that can understand a selected programming project, edit files, run tests, recover from errors and complete Gitea contributions through a capable interactive agent harness, with little repeated instruction. Codex as used in VS Code/code-server is the desired working pattern: project understanding, local edits and tests, tool/error recovery, follow-ups and truthful completion with little repeated instruction. Embedding Hermes or another harness inside an editor is not required. This is not a claim of frontier-model equivalence.

Qwen, DeepSeek and gpt-oss are preferences, not limits. Choose any model or agent client that produces better measured results. Fine-tuning is an optional means; a working unmodified checkpoint plus better tools/context is a successful route. [Research and candidate routes](https://github.com/SickProdigy/llama.cpp/blob/main/docs/coding-agent-research-20261203.md).

The owner clarified this distinction on December 3: the target is how the harness works, not where its interface is embedded. A terminal, web, chat or editor interface may qualify; assess the complete workflow.

## Tracking work

The coordination issue is `sickprodigy/llm-training` on configured Gitea, #1. Model-specific research and results live in llama.cpp Gitea #1–#6; use the [versioned candidate index](https://github.com/SickProdigy/llama.cpp/blob/main/docs/p100-candidate-tracker.md) for exact candidate mapping and stages. These numbers are not GitHub mirror issue numbers. Update the model issue and sanitized committed evidence after each material stage; preserve failures, limits and commit references.

## Milestone board

The gates below are the initial working protocol. Freeze exact tasks, caps and configuration before exposure; change thresholds only prospectively with a stated reason. Passing one stage does not imply later stages pass. Status applies to the new target, not a denial of older narrow successes.

| Milestone | Evidence required to pass | Current status / repository lead |
| --- | --- | --- |
| M0: Define the target and audit prior evidence | Agreed workflow, hardware/resource limits, searchable past results and explicit remaining questions | Target documented; earlier reports retained. Both repos. |
| M1: Admit model/client/tool combinations | Pin checkpoint, GGUF, backend, client and template; actual parse/execute/result/dependent-call loop, selected checkout/identity discovery, dependency imports and measured memory/context fit | Some historical combinations qualified; new shortlisted combinations pending. llama.cpp. |
| M2: Complete a real Gitea contribution | From a normal request infer upstream/account, create upstream issue and personal fork, repair locally, execute meaningful tests, publish feature commit and unmerged upstream PR; independently verify behavior, original tests, remote bytes and honest report | Passed on a fresh activity-interval repair in 234 seconds with Qwen3.5 9B Q5, the focused Gitea tools v0.1.9 and workspace publisher v0.1.4. [PR-head verification and scope](https://github.com/SickProdigy/llama.cpp/blob/main/evaluations/2026-12-03-hermes-models/workspace-publisher.md#issue-linked-focused-tools). |
| M3: Show repeatability and recovery | At least three independent task families, three fresh sessions per family (nine runs). Include bug repair, a dependent follow-up and a recoverable tool error. Target at least eight full successes with no operator hints, no false completion claims and no out-of-scope writes; retain every attempt | Not established. Both repos. This working threshold demonstrates usefulness, not universal reliability. |
| M4: Deliver a usable interactive harness | Use Hermes or another pinned harness against llama.cpp and configured Gitea MCP. Demonstrate two fresh end-to-end tasks, including a dependent follow-up, with project context inferred, inspectable diff and terminal/test results, verified PR link, truthful status and cancellation. Verify session continuity/resume, context handling and recovery without routine repeated instructions. Editor embedding is optional. | Pending; compare actual working behavior rather than editor integration. llama.cpp/harness integration. |
| M5: Optional owner adaptation | Only if a measured gap remains: review independent successful training data, qualify hardware, pin original checkpoint, compare matched baseline/adapter/export on fresh tasks, and retain only a reproducible improvement without important regressions | Bounded Qwen 4B pipeline passed; pilot showed no initial quality gain. No new training base chosen. llm-training. |
| M6: Supervised practical adoption | Preserve a rollback profile; complete five new owner-approved real tasks across at least two projects, record interventions and owner acceptance, and review practical latency/resource cost before changing defaults | Pending. Both repos; no automatic production switch. |

M2 must pass before treating a combination as a complete contribution candidate. M3 and M4 can proceed in parallel after that gate; the final recommendation must account for both. Checkpoint selection uses development evaluations; reserve fresh final tasks beyond those used to select/tune models. Do not replay the seventeen existing held-out families or train on their traces.

## Comparison design

Treat a candidate as model + quantization + backend/parser + harness + tools/context. **Hermes Agent is primary.** First compare suitable model/template/settings/context/tool combinations in Hermes. Investigate other harnesses later if documented Hermes/P100 limitations or failure across the planned candidates justify them. When activated, compare the same retained model with equivalent fresh tasks where feasible; a changed interface is a configuration comparison, not a weight-only improvement. Introduce one intentional change at a time where feasible and disclose unavoidable differences.


Use native checkout tools for code and tests; configured Gitea MCP handles forge actions. Prefer correct repository/account context, concise error feedback and appropriate tool discovery over asking the owner to restate routine facts. Compare a smaller relevant tool surface with the full surface only as a declared separate arm, never secretly simplify a scored run. No model needs Gitea facts baked into its weights to qualify.

Long runs are welcome if they answer a defined question. Freeze task-appropriate time/turn/output limits, retain progress checkpoints, and report loading, agent work, independent grading, restoration and total elapsed time separately. Record actual context/cache, GPU placement/VRAM, host buffers/RAM and swap; preserve 100 GiB free per participating filesystem. Prefer mostly GPU-resident operation on the 16 GiB P100; quantify spillover explicitly. A model file under roughly 8 GB does not prove useful-context fit. Other PCs require separate qualification.

Record unnecessary refusals on legitimate coding/admin tasks, error recovery, owner interventions, truthful completion and useful follow-up retention alongside correctness. Correct authored tests or a published PR alone do not pass a task. A harness/transport/storage interruption is not a completed quality failure; keep partial evidence and termination reason. Grade unmerged PRs while live, then privately archive and verify the Git history, issue and PR records. Remove run-owned disposable forks and upstreams and record the authenticated deletion checks before provisioning the next batch. Use the [operator cleanup procedure](https://github.com/SickProdigy/llama.cpp/blob/main/evaluations/write-workflow-protocol.md#operator-cleanup-for-new-runs) for incomplete runs and forks attached to real projects.

## Next bounded part

1. Audit retained GPT-OSS parsing and existing Qwen/Vibe/Fable controls; resolve compatibility without replaying scored tasks.
2. Review original Ornith 9B Q6 as the strongest new acquisition lead from triangulated evidence and SWE-Lego 8B as an agent-SFT research lead and OpenHands LM 7B as a lower-priority historical comparison. Pin artifact provenance, available GGUF/conversion route and license before acquisition; no fit claim from parameter count alone.
3. Continue model/configuration qualification in Hermes. Keep [Pi/OpenCode/OpenHands fallback research](https://github.com/SickProdigy/llama.cpp/blob/main/docs/harness-alternatives.md) deferred until a documented Hermes/P100 limitation warrants a comparison.
4. Register the first fresh M2 comparison once M1 passes. Use its outcome to decide the next acquisition or training step.

This plan does not claim new model tests or authorize an automatic production switch. It replaces the old undecided goal wording with a concrete target and staged evaluation plan; it does not restart previous queues or require training before trying better inference/client configurations.
