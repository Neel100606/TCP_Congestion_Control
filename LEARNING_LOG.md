# Learning log

One entry per milestone. Each entry records what we built, what it taught us, and the questions still open.

Template for each entry:

```
## M<id>: <title>  (date)
- Built:
- Learned:
- Open questions:
- Self-check answers (short):
```

---

## M0.1: Project skeleton and git check (2026-12-21)
- Built: `LEARNING_LOG.md`, `README.md`, `.gitignore`. `ROADMAP.md` was already there.
- Learned: Untracked and staged are different states in git. Keep generated output out of the repo with `.gitignore`.
- Open questions: none.
- Self-check answers: see "Self-check questions and model answers" below.

## Stage 1 (M1.3 to M1.14), built in one pass at your request (2026-12-21)
Committed in `a56e754`. Self-check answers pending.

- **M1.3 link:** `tcp_sim/link.py`. BottleneckLink serves 0.833 packets/ms at 10 Mbps, carrying fractional credit between ticks. Credit is not banked while idle. DelayLine is a heap that releases items when due. Learned: a fractional rate needs a carry, or low bandwidths send nothing.
- **M1.4 random loss:** `tcp_sim/loss.py`. Bernoulli drop with a seeded RNG. Learned: a fixed seed makes runs repeatable and fair across algorithms.
- **M1.5 sender and simulator:** `tcp_sim/sender.py`, `tcp_sim/simulator.py`. Window-based sender, ACK clocking, and a fixed order of work per tick. Loss notices reach the sender one RTT after a drop, which is a simplification (real TCP uses duplicate ACKs or SACK). Learned: the order of steps within a tick matters.
- **M1.6 sanity checks:** `tests/test_sim_sanity.py`. All three regimes pass. Learned: a fixed window with a start-up burst loses packets at the start even when the steady state has no loss, so the loss check must start after warm-up.
- **M1.7 Reno:** `tcp_sim/cc/base.py`, `tcp_sim/cc/reno.py`. Once-per-RTT reduction rule in the base class. The sawtooth test shows about 67.5 packets falling to 33.8, every ~2 s, which matches BDP + buffer. Learned: the first peak (about 100) is slow-start overshoot, caused by the one-RTT loss-notice delay.
- **M1.8 Cubic:** `tcp_sim/cc/cubic.py`. Core rules plus the TCP-friendly region (added in the follow-up below). No fast convergence. Learned: K is the time to get back to W_max, about 4.2 s for W_max = 100.
- **M1.9 metrics:** `tcp_sim/metrics.py`. Throughput, utilisation, RTT and queue delay (mean and p95), loss rate, Jain's index.
- **M1.10 multi-flow:** two Reno flows on one link reach Jain > 0.95.
- **M1.11 env:** `rl_env/tcp_env.py`. Gymnasium-style reset and step. Now a `gymnasium.Env` subclass (Gymnasium 1.4.0, see the follow-up below).
- **M1.12 features:** `rl_env/features.py`. Six scale-free features over 10 MIs. The throughput ratio compares with the previous MI, so a doubling gives 2.0.
- **M1.13 reward:** `rl_env/reward.py`. Throughput term minus delay and loss penalties.
- **M1.14 baselines:** `eval/run_baselines.py`, `eval/plots.py`. 48 runs (2 algorithms x 2 bandwidths x 2 delays x 3 buffers x 2 loss rates), output to `experiments/` (git-ignored).
  - Reno under 1% loss at 100 ms RTT reaches utilisation 0.18. The Mathis formula predicts about 0.15.
  - Cubic under the same loss does worse than Reno (0.09). Likely cause at the time: no TCP-friendly region. The follow-up below adds it, and Cubic still trails Reno.

## Stage 1 follow-up (approved): Gymnasium and Cubic friendly region (2026-12-21)
Committed in `a56e754`.

- **Gymnasium 1.4.0** installed in `.venv` (approved). `requirements.txt` refreshed.
- **TcpEnv** is now a `gymnasium.Env`. Observation space: unbounded Box, float32. Action space: Box [0.5, 2.0]. `check_env` passes (87 tests pass in total).
- **Checker warnings to fix later:** (1) the action range is not symmetric around 0; PPO works better with [-1, 1]. (2) The observation has no finite bounds; the running normaliser in M2.2 will address this.
- **Cubic TCP-friendly region** (RFC 8312): W_est grows by ALPHA = 0.529 packets per RTT, and the target is max(cubic, W_est). Test: from 7 packets, 25 RTTs give about 20.
- **Effect on the grid:** Cubic improved under 1% loss (10 Mbps, 100 ms: 0.09 to 0.15; 50 Mbps, 100 ms: 0.02 to 0.03). It still trails Reno (0.18 and 0.034). Likely remaining causes: this is a simplified Cubic (no fast convergence, no HyStart, no cwnd cap), and the single seed.

## Stage 1 summary (2026-12-21)

**Status: complete for Stage 1's code, tests and baselines.** The CP2 review below is written by Claude, since Neel chose not to answer the self-checks. Neel's own self-check answers remain open and are not required to close the code work.

**What the stage built:** a tick-based simulator (one bottleneck link, drop-tail buffer, random loss, delay lines, multiple flows), Reno and Cubic, metrics, a Gymnasium environment whose action is a cwnd multiplier, and a 48-run baseline grid. Tests: 87, all passing.

**Lessons worth keeping:**
- A fractional link rate needs a credit carry, or slow links send nothing. The credit must not be banked while the queue is empty.
- The order of work inside one tick changes the results.
- Start-up bursts overflow the buffer even when the steady state has no loss, so measure after warm-up.
- Loss notices arrive about one RTT late. That causes slow-start overshoot (Reno peaks near 100 packets before its first halving).
- Reno under random loss matches the Mathis formula (about 0.18 vs 0.15 predicted at 1% loss, 100 ms RTT). The simulator agrees with theory here.
- Cubic does not beat Reno under random loss in our implementation (0.15 vs 0.18). Real Cubic usually does better on long links, so this gap is unresolved.

**Open for Stage 2:**
- Change the action range to [-1, 1] for PPO (checker warning).
- Normalise observations (M2.2). The observation has no finite bounds.
- The grid uses one seed. Stage 4 needs several seeds before we trust differences.
- Self-check answers for M1.3 to M1.14 (questions listed in the chat summary) are still pending.

## Stage 2 complete (2026-12-21). Not committed.

**Installs (approved):** PyTorch 2.16.0 (CPU build; the machine has an NVIDIA GPU, but these networks are tiny, so CPU is fine) and Stable-Baselines3 2.9.2, used only as a reference. `requirements.txt` refreshed.

- **M2.1 MLP** (`agents/nets.py`): Linear, Tanh, Linear. Tests: shapes, a 4-point XOR fit below 0.001 loss, gradients reach every layer. Learned: without a non-linearity, stacked linear layers are just one linear layer.
- **M2.2 normaliser and replay buffer** (`agents/normalizer.py`, `agents/replay.py`): see the partial entry below.
- **M2.3 DQN** (`agents/dqn.py`): epsilon-greedy with linear decay, replay, target network synced every N learn steps, Huber loss, Bellman target `r + gamma (1 - done) max Q_target(s')`. Tests: the Bellman target by hand, the target network changes only at sync, epsilon schedule, learning the best action of a 5-action bandit, and agreement with SB3 DQN. Result: greedy action 2 on all 4 seeds, same as SB3.
- **M2.4 PPO** (`agents/ppo.py`): Gaussian policy with state-independent log-std, value network, clipped objective, minibatch updates with gradient clipping. Tests: the clipped loss by hand in four cases (large ratio with positive and negative advantage, small ratio, ratio inside the clip range). Learning: policy mean 0.28 to 0.30 on all 4 seeds (best action 0.3). SB3 gives 0.295.
- **M2.5 GAE** (`agents/ppo.py`, `compute_gae`): tests by hand: lambda 0 is one-step TD, lambda 1 with gamma 1 is the full sum of rewards, bootstrapping from the last value, and no leakage across episode boundaries (a terminal step cuts off the future).
- **Toy environments** (`agents/toy_envs.py`): a 5-action bandit and a continuous target at 0.3. Known answers, so the agents can be checked.
- **Action range** (from the previous step): the window multiplier is 2**a with a in [-1, 1].
- **Tests:** 116 pass, in about 32 s.

**CP3 review (written by Claude).** DQN target: `y = r + gamma (1 - done) max_a' Q_target(s', a')`. The target network is a frozen copy, synced every N steps. Loss: Huber on Q(s, a) vs y. PPO clipped loss: `-min(r A, clip(r, 1-eps, 1+eps) A)`, where r = pi_new / pi_old. It stops the policy moving far in one update, and the clip only applies in the direction the advantage pushes. GAE recursion: `A_t = delta_t + gamma lambda (1 - done) A_{t+1}`, with `delta_t = r_t + gamma V_{t+1} (1 - done) - V_t`.

**Not yet done:** the toy checks don't use the normaliser. Stage 3 will wire the normaliser into training with TCP features. The grid results are still one seed each. Stage 3 needs several seeds.

## Stage 2, partial (NumPy-only parts, 2026-12-21). Not committed.

PyTorch is NOT installed yet. Stage 2 M2.1 and everything after it needs it, and the brief requires asking first.

- **Action range changed (Stage 1 follow-up):** the action is now `a` in [-1, 1], and the window is multiplied by `2**a` (so 0.5 to 2.0). Symmetric in log space, which suits PPO. `prev_action` now stores `a`. Test added: action 0 leaves the window unchanged, action -1 halves it.
- **M2.2 normaliser** (`agents/normalizer.py`): running mean and std with Welford's method, clipped to ±10, saveable with `state_dict`. Tests match NumPy to 1e-9.
- **M2.2 replay buffer** (`agents/replay.py`): fixed-size ring buffer, random mini-batches, oldest transitions overwritten first.
- **Tests:** 97 pass.
- **Still open:** the checker warns that the observation space is unbounded. The normaliser addresses it during training.

## CP2 review: Stage 1 (written by Claude, 2026-12-21)

**1. One packet's life.** The sender checks that it has room in its window (cwnd). It sends a packet and it enters the drop-tail buffer. If the buffer is full, the packet is dropped and the sender learns about it one RTT later. Otherwise the link serves it, at about 0.83 packets per ms at 10 Mbps. It then travels for the one-way delay to the receiver. The receiver's ACK travels back, also taking the one-way delay. When the ACK reaches the sender, it frees a slot and gives an RTT sample. That RTT is the base RTT plus the time spent waiting in the buffer.

**2. The four sanity regimes.** Below the BDP, a fixed window sees the base RTT and no queue. Between the BDP and BDP plus buffer, the link is full and the queue holds W minus BDP packets, with no loss once start-up is over. Above BDP plus buffer, packets overflow and are dropped. Reno's sawtooth is the fourth check. It oscillates between about half and all of BDP plus buffer.

**3. Reno's rules.** In slow start, the window grows by one packet per ACK, so it doubles each RTT. In congestion avoidance, it grows by one over the window per ACK, about one packet per RTT. On loss, it halves the window, but only once per RTT.

**4. Cubic's rules.** After a loss, the window drops to 70 percent of the peak W_max. It then follows C(t - K)^3 + W_max, where K is the cube root of W_max(1 - beta)/C. The TCP-friendly estimate grows by about 0.53 packets per RTT, and Cubic uses whichever is larger.

**5. The Cubic gap (open).** Across three seeds, Reno beats Cubic by about 10 percent on every lossy link (for example, 0.162 vs 0.140 on 10 Mbps and 100 ms with 1% loss). The seed spread is about 0.02. The gap is real in my implementation. Candidate causes, not yet tested: the per-ACK TCP-friendly update may grow too slowly relative to Reno; the cubic curve may be too flat after K at these window sizes; and real Linux Cubic has details we omit, such as fast convergence and a cap on growth per ACK. Testing these is a Stage 4 ablation, not a Stage 1 blocker.

**6. Stage 1 status.** The simulator, baselines, metrics and environment are built and tested. The results are reproducible across seeds for the grid's current settings. One known gap is recorded above, and two items move to Stage 2: the action range change and observation normalisation.

## Self-check questions and model answers (M0.1 to M1.14)
Model answers are written by Claude for review. Neel has not answered M0.1, M0.2 and M1.3 to M1.14 yet. Replace the model answer with Neel's own answer when given.

**M0.1 (git)**
1. Untracked vs staged. *Model:* untracked means git does not track the file yet. Staged means it was added with `git add` and is ready for the next commit.
2. Why `experiments/` is git-ignored. *Model:* its files are generated, large and reproducible from the code. Committing them would bloat the repo.

**M0.2 (environment)**
1. Why a venv. *Model:* it isolates packages per project, so versions don't clash with other projects or the system Python.
2. What pinning protects against. *Model:* a future release of a package silently changing results or breaking the code.

**M1.3 (link)**
1. Why fractional credit. *Model:* 0.833 packets per ms is not a whole number. Carrying the leftover forward gives the right average rate. Without it, a slow link could send nothing.
2. RTT of one unloaded packet. *Model:* 2 x one-way delay + transmission time. At 10 Mbps with 20 ms one-way: 40 + 1.2, about 41 ms.

**M1.4 (random loss)**
1. Why random loss hurts Reno more than the capacity lost. *Model:* Reno reads every loss as congestion and halves its window, even when the link has spare capacity.
2. Why a fixed seed. *Model:* the same losses happen on each run, so failures can be reproduced and algorithms compared on identical conditions.

**M1.5 (sender)**
1. Does cwnd or the link limit the sending rate? *Model:* while the window is below the BDP, cwnd limits it: rate is about cwnd / RTT. Once the window passes the BDP, the link limits it, and the extra packets queue.
2. What happens if ACKs stop? *Model:* the sender sends nothing new, because each ACK frees a slot. It stalls until a timeout, which we don't model.

**M1.6 (sanity checks)**
1. Window at 0.5 BDP: RTT and throughput. *Model:* RTT is the base RTT (about 41 ms). Throughput is about 16.7 / 0.041 = about 407 packets/s, roughly 4.9 Mbps, half the link.
2. Why no loss between BDP and BDP + buffer. *Model:* the queue holds only W minus BDP packets, which is less than the buffer, so nothing overflows.

**M1.7 (Reno)**
1. Why Reno halves instead of dropping to zero. *Model:* halving keeps the pipe mostly full. Dropping to zero would waste most of the capacity.
2. Sawtooth if the buffer doubles. *Model:* the window can grow higher before loss, so the sawtooth gets taller and slower, and queueing delay rises.

**M1.8 (Cubic)**
1. What K means and why it is a cube root. *Model:* K is the time from a loss until the curve returns to W_max. Solving W_max(1 - beta) = C K^3 gives a cube root.
2. Why Cubic beats Reno on long RTTs. *Model:* Reno grows one packet per RTT, which is slow on long links. Cubic grows with elapsed time, so it fills long links faster.

**M1.9 (metrics)**
1. Why p95 beats the mean. *Model:* the mean hides the bad tail. p95 shows the delay that 1 in 20 packets experiences.
2. Jain's index for [3, 1]. *Model:* (3 + 1)^2 / (2 x (9 + 1)) = 16 / 20 = 0.8.

**M1.10 (multi-flow)**
1. Why the first flow often wins early. *Model:* it fills the buffer alone before the second flow joins, so it gets more throughput at first. Fairness appears only over time.
2. What the shared queue does to RTT. *Model:* each flow's RTT includes the time its packets wait behind the other flow's packets.

**M1.11 (environment)**
1. `terminated` vs `truncated`. *Model:* terminated means a real end state was reached. Truncated means the episode stopped for an outside reason, such as a time limit. Our 100-interval limit uses truncated.
2. Why one step is about one RTT. *Model:* the effect of an action only shows up after about one RTT. Acting every tick would give the agent no new information.

**M1.12 (features)**
1. Ratios vs absolute values in ms. *Model:* a ratio such as RTT / minimum RTT means the same on any link. "40 ms" alone does not tell you whether the queue is building.
2. What a positive latency gradient means. *Model:* RTT is rising, so packets are queueing: the sender is faster than the link.

**M1.13 (reward)**
1. A way an agent could game a throughput-only reward. *Model:* keep the buffer full. Throughput stays high, and the RTT cost is ignored.
2. What a higher delay weight does. *Model:* the policy trades some throughput for shorter queues. It uses a smaller window, so the link runs slightly under full.

**M1.14 (baselines)**
1. Why every algorithm needs the same seeds and links. *Model:* so differences come from the algorithm, not from lucky loss patterns.
2. A surprising result on deep buffers. *Model:* full utilisation with a 300 ms-plus p95 delay is expected from loss-based TCP. The surprise would be low delay there.

## M1.2: Drop-tail queue (2026-12-21)
- Built: `tcp_sim/queue.py` (DropTailQueue: bounded FIFO, drops the new packet when full, counts accepted and drops), `tests/test_queue.py` (8 tests, including a conservation check: offered = accepted + drops, accepted = dequeued + waiting).
- Learned: drop-tail drops the newest packet, not the oldest. Packets already waiting keep their place. The drop is the congestion signal TCP reacts to. BDP = bandwidth x RTT. For 10 Mbps and 40 ms, BDP is 50,000 bytes, about 33 packets.
- Open questions: none yet.
- Self-check answers:
  1. The newest packet (the one arriving while full) is dropped; waiting packets keep their place. A full buffer means every packet that gets in waits behind the whole buffer, so delay is about buffer size / link speed. The sender learns of the drop only after about one RTT.
  2. BDP = 10,000,000 bits/s x 0.040 s = 400,000 bits = 50,000 bytes. 50,000 / 1500 = 33.3 packets, so about 33 (round up to 34 to hold the full BDP).

## M1.1: Packet and tick clock (2026-12-21)
- Built: `tcp_sim/packet.py` (Packet dataclass, 1500-byte default), `tcp_sim/clock.py` (Clock with 1 ms ticks), `tests/test_clock.py`, `tests/test_packet.py`. 9 tests pass.
- Learned: a discrete-tick simulator checks the world once per tick. Anything between ticks is handled at the next tick, so the error is at most 1 ms. That is fine for 10 to 200 ms RTTs. Integer time keeps `now_ms` exact.
- Open questions: none yet.
- Self-check answers:
  1. Ticks: each 1 ms round is the same simple loop, which is easy to read and debug. An event queue is faster but jumps around.
  2. Error: (b). Events are rounded to the next tick. Error is up to 1 ms, which matters for very short RTTs.
  3. Integer: exact arithmetic. Floats accumulate rounding errors.

## M0.2: Python environment (2026-12-21)
(Note: the venv's Python version is 3.12.10. See the Built line.)
- Built: `.venv` (Python 3.12.10, as pytest reports it; my earlier note said 3.12.11, which was the system `python`, not the venv), `requirements.txt` (pinned with `pip freeze`). Installed numpy 2.5.5, matplotlib 3.11.2, pytest 9.2.0.
- Learned: A venv keeps the project's packages separate. Pinned versions make results reproducible.
- Open questions: none.
- Self-check answers: see "Self-check questions and model answers" below.
