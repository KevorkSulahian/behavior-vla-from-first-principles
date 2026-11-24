# Video chapter → module map

Source: the timestamped transcript (`research/source_docs/…txt`). The video itself was **not watched**.
Chapter boundaries come from the deep-research report and need to be re-confirmed against the video description.
The finer timestamps below were read from the transcript.

| Chapter | Modules | Fine-grained claims (transcript time → claim id) |
|---|---|---|
| 00:00 Intro | M00 | 00:11 1st place, NeurIPS 2025 · 00:19 code/report/weights released (C-SRC-001) |
| 01:12 BEHAVIOR overview | M01–M03 | 01:22 OmniGibson on Isaac Sim · 01:58 parallel-jaw grippers · 02:17 three cameras (C-ENV-002) |
| 04:00 Dataset + task examples | M03, data explorer | 04:08 10,000 demos / 1,200+ h (C-DATA-001) · 04:56 radio task · 05:19 teleop speed |
| 10:57 Solution overview | M09–M13 | 13:04–13:48 50 task embeddings replace language (C-TASK-001) · 13:59 224×224 RGB + proprio (C-ENV-002) · 14:56 delta actions + per-timestamp norm (C-ACT-001, C-ACT-003) · 15:48 Tedrake attribution (C-ACT-004) |
| 15:58 System 2 | M14–M16 | 17:11–17:51 radio ambiguity · 19:40 5–15 stages (C-STAGE-001) · 20:33 equal split (C-STAGE-002) · 22:31–23:48 attention blocks (C-MASK-001) · 24:12–25:02 tracker (C-STAGE-005) · 28:14 no recovery data (C-RECOV-001) · 28:42 gripper rule (C-GRIP-001) |
| 29:01 Action correlation & FM | M05, M06, M10, M17 | 29:32 23 DOF (C-ENV-001) · 29:48 690 (C-CORR-001) · 36:28 0.9999 toy (C-TOY-001) · 43:15–43:26 correlated noise (C-CORR-004) · 44:23–44:44 shrink to identity (C-CORR-003) |
| 45:49 Trainable mixed-layer attention | M08, M09, M18 | 49:33 separate weights for VLM vs actions · 54:22–54:47 identity init (C-KV-001) · 56:30–57:01 15 samples (C-FLOW-003) · 57:33–57:47 compute (C-TRAIN-001, C-EVAL-001) |
| 58:12 Inference optimization | M21–M23 | 59:36 shaking without fixes · 60:39–60:57 30/26/4 (C-INP-001) · 61:03 "soft" (C-INP-003) · 62:12–62:44 regression intuition · 62:49–64:15 compression, cubic, DOT, Helix (C-COMP-001) |
| 1:04:23 Results & rollouts | M27–M32 | 65:33 ~26% q · 66:48–67:01 q vs full success 11–12% (C-METRIC-002) · 68:01+ radio rollout |
| 1:25:43 Summary/outro | M32, M36 | 83:42 no recovery data · 86:53–86:59 recovery via teleop / RL |
