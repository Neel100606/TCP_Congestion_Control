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
- Learned: (to fill in after your review)
- Open questions: (to fill in)
- Self-check answers: (to fill in)

## Stage 1 (M1.3 to M1.14), built in one pass at your request (2026-12-21)
Not committed yet. Self-check answers pending.

- **M1.3 link:** `tcp_sim/link.py`. BottleneckLink serves 0.833 packets/ms at 10 Mbps, carrying fractional credit between ticks. Credit is not banked while idle. DelayLine is a heap that releases items when due. Learned: a fractional rate needs a carry, or low bandwidths send nothing.
- **M1.4 random loss:** `tcp_sim/loss.py`. Bernoulli drop with a seeded RNG. Learned: a fixed seed makes runs repeatable and fair across algorithms.
- **M1.5 sender and simulator:** `tcp_sim/sender.py`, `tcp_sim/simulator.py`. Window-based sender, ACK clocking, and a fixed order of work per tick. Loss notices reach the sender one RTT after a drop, which is a simplification (real TCP uses duplicate ACKs or SACK). Learned: the order of steps within a tick matters.
- **M1.6 sanity checks:** `tests/test_sim_sanity.py`. All three regimes pass. Learned: a fixed window with a start-up burst loses packets at the start even when the steady state has no loss, so the loss check must start after warm-up.
- **M1.7 Reno:** `tcp_sim/cc/base.py`, `tcp_sim/cc/reno.py`. Once-per-RTT reduction rule in the base class. The sawtooth test shows about 67.5 packets falling to 33.8, every ~2 s, which matches BDP + buffer. Learned: the first peak (about 100) is slow-start overshoot, caused by the one-RTT loss-notice delay.
- **M1.8 Cubic:** `tcp_sim/cc/cubic.py`. Core rules only (no TCP-friendly region, no fast convergence). Learned: K is the time to get back to W_max, about 4.2 s for W_max = 100.
- **M1.9 metrics:** `tcp_sim/metrics.py`. Throughput, utilisation, RTT and queue delay (mean and p95), loss rate, Jain's index.
- **M1.10 multi-flow:** two Reno flows on one link reach Jain > 0.95.
- **M1.11 env:** `rl_env/tcp_env.py`. Gymnasium-style reset and step, not yet a subclass of gymnasium.Env (Gymnasium is not installed; installation needs approval).
- **M1.12 features:** `rl_env/features.py`. Six scale-free features over 10 MIs. The throughput ratio compares with the previous MI, so a doubling gives 2.0.
- **M1.13 reward:** `rl_env/reward.py`. Throughput term minus delay and loss penalties.
- **M1.14 baselines:** `eval/run_baselines.py`, `eval/plots.py`. 48 runs (2 algorithms x 2 bandwidths x 2 delays x 3 buffers x 2 loss rates), output to `experiments/` (git-ignored).
  - Reno under 1% loss at 100 ms RTT reaches utilisation 0.18. The Mathis formula predicts about 0.15.
  - Cubic under the same loss does worse than Reno (0.09). Likely cause: no TCP-friendly region.

## Stage 1 follow-up (approved): Gymnasium and Cubic friendly region (2026-12-21)
Not committed yet.

- **Gymnasium 1.4.0** installed in `.venv` (approved). `requirements.txt` refreshed.
- **TcpEnv** is now a `gymnasium.Env`. Observation space: unbounded Box, float32. Action space: Box [0.5, 2.0]. `check_env` passes (87 tests pass in total).
- **Checker warnings to fix later:** (1) the action range is not symmetric around 0; PPO works better with [-1, 1]. (2) The observation has no finite bounds; the running normaliser in M2.2 will address this.
- **Cubic TCP-friendly region** (RFC 8312): W_est grows by ALPHA = 0.529 packets per RTT, and the target is max(cubic, W_est). Test: from 7 packets, 25 RTTs give about 20.
- **Effect on the grid:** Cubic improved under 1% loss (10 Mbps, 100 ms: 0.09 to 0.15; 50 Mbps, 100 ms: 0.02 to 0.03). It still trails Reno (0.18 and 0.034). Likely remaining causes: this is a simplified Cubic (no fast convergence, no HyStart, no cwnd cap), and the single seed.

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
- Learned: (to fill in after your review)
- Open questions: (to fill in)
- Self-check answers: (to fill in)
