# Addendum to the thesis (23 December 2026)

The PDFs and the LaTeX source in this folder are the thesis as submitted in October 2026. They have not been changed. The project went on, and
the work since then answers several of the limitations stated in Section "Limitations". Where the two differ, use the main `README.md`
("Final results") and `papers/technical/`.

| Topic | October thesis | December result |
|---|---|---|
| Seeds | At most three per learner | Ten per learner at 25 cells, and a second, unseen test window (23-31 December 2013) |
| Off-policy learner against the richest tuned rule | +0.001 to +0.005 | Level with it on the week over ten seeds (-0.001 +/- 0.006). MAPPO and IPPO keep their +0.009, on every seed |
| Strongest opponent | Tuned rule | Stochastic MPC, 0.907 against MAPPO's 0.908 on the twin's own model |
| Forecaster | Trained once, no published spatio-temporal baselines | Three seeds, ablation, eight baselines. Graph WaveNet is better than our TGNN (29.6% against 27.4% error reduction at 10 minutes) |
| City scale | One day, rules only | 16 days, all 10,000 cells: the actor trained on 25 cells beats every rule and is within 0.001 of the MPC |
| Twin gate | Tested on the model it predicts with | Also audited against packet-level outcomes: false approvals below 1%, but many wrong rejections when proposals are poor |
| Packet-level validation of the controllers | Not done | Every controller re-scored on 750 Simu5G runs of slice partitions: on the training block MAPPO leads what was designed on the twin (0.9506; stochastic MPC 0.9457), but on 32 other city blocks the stochastic MPC is level or ahead |
| Dealing with the twin's error | Not done | Training on perturbed twins does not help. Correcting the twin with 24 chosen Simu5G operating points gives the stochastic MPC 94% of the gain of the full packet-level model on the unseen blocks |
| Other packet-level networks | Not done | The correction, tested under a protocol published beforehand, recovers 78%, 95% and 82% of the gain with bursty traffic, 1 ms slots and a maximum-C/I scheduler. The ranking of the learners does not carry over |
| Twin that corrects itself | Not done | Learning only from met/missed delay targets in operation, it recovers 92% to 99% of the gain on four networks and follows a sudden change within about a day; under bursts it is worse than the uncorrected twin for the first four hours |
| Noticing a change | Not done | An alarm that drops outdated evidence and a plain three-hour memory both remove the loss after a sudden change on average. The alarm missed the pass mark published beforehand and is hardly better than the short memory |
| Is the packet-level table right? | Not checked | Right for all 270 random decisions, but only for 86% of 96 decisions close to the limit (a single simulator run: 94%); worth about 0.0005 of reward |
| Simu5G load sweep | Rank correlation 0.93 | 0.90 after correcting a scheduler defect in Simu5G 1.7.0. The finding on the curve's shape is unchanged (knee at 93% against 68% of capacity) |
