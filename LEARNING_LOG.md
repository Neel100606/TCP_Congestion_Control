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
