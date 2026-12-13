# RunPod ORPO · PR #33

Append decisions below in Pacific time.

- 2026-12-13 11:54 PST — Adapt the Qwen2-72B ORPO demo with 1,500 preference pairs and two epochs. Target Dec 14 for the walkthrough, measured runtime and cost, and deploy link.
- 2026-12-13 11:54 PST — Try Qwen4-35B-A3B → Qwen3.8-27B → Qwen3-32B. Test one optimizer step on H100 first. Use the same passing model and settings on B300. Time training only.
- 2026-12-13 11:54 PST — RunPod CLI installation underway. No GPU runs yet. Cap each GPU at 24 hours and combined storage at 1 TB. Stop idle Pods and delete volumes after export.
- 2026-12-13 11:58 PST — Keep agent files under memory/. Track dated decision logs only. Reserve the project root for code, README and Git rules.
- 2026-12-13 12:17 PST — Stock bitsandbytes skips Qwen4 experts and n-gram embeddings (~98 GiB BF16 combined). First H100 candidate is Qwen4-35B-A3B-FP8 with attention LoRA. Untested.
- 2026-12-13 12:56 PST — H100 SXM 80 GB attempt 1 ended during download. Launcher missed ssh.ip/port and hit 10 min timeout. Pod deletion verified, ~$0.74 GPU. Local token/mask and tiny CPU optimizer checks passed.
- 2026-12-13 13:08 PST — PASS Qwen4-35B-A3B-FP8 on 1× H100 SXM 80 GB. One 1,024-token ORPO pair, loss 1.46922, LoRA Δmax 2e-6, 62.56/63.44 GiB allocated/reserved peaks, 165.58 s cold. Retry Pod deleted. ~$1.44 GPU total across both attempts. Next measure warm steps before projecting cost.
- 2026-12-13 13:13 PST — Simplified smoke.py and README. Pinned dataset row 18928 matches the seeded pair. Token IDs, masks, trainer defaults and tiny CPU update passed locally. GPU result is from 0d3d9ac.
- 2026-12-13 13:26 PST — Added optional W&B summaries and private HF adapter export after timing. H100 metrics backfilled offline. Tiny CPU reload, mock Hub round trip and offline logging passed. Live uploads pending.
- 2026-12-13 13:28 PST — Split cleanup into two local skills under memory/skills/. Use qwen-orpo-review for code and folder structure, benchmark-writing for public text. Run both before sharing.
- 2026-12-13 13:29 PST — PR #33 handoff. Both cleanup passes completed locally. Claude Code to commit smoke.py, README.md and this log, push, then refresh the draft overview from local memory/PR_OVERVIEW.md. B300 and live exports remain untested.
