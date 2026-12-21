# ROADMAP: RL-based TCP Congestion Control (learning-first build)

**Status:** Draft, waiting for your approval. No project code has been written.

## 0. How we will work (ground rules)

- **One small piece at a time.** Each milestone (M) below is about 1 to a few hours.
- **Before each milestone:** I explain in plain language what we build and why.
- **After each milestone:** I explain what the code does and how you can check it yourself.
- **Stop and confirm** before moving to the next milestone. Never build two pieces at once.
- **Ask first** before installing packages, running long jobs (training runs, big sweeps) or deleting files.
- **Simple, commented code** over clever code. Every component gets tests.
- **Logs:** `LEARNING_LOG.md` records what each milestone taught us and your open questions. It is created in M0.1.
- **Checkpoints (CP):** marked with a pause. At a checkpoint you must be able to explain the code in your own words before we continue. I will quiz you briefly.
- **GitHub:** all GitHub actions are done with `git` commands on your machine, using your credentials and account. I will not add myself as a collaborator, will not use the GitHub web UI or API to change repo access, and will not push or pull unless you ask me to, through commands.

### Notation used below
- **Goal:** what this milestone achieves.
- **Concepts first:** what to understand before the code (short explanation or a pointer).
- **Build:** exactly what we write.
- **Test:** how we check it.
- **Proof:** the output or plot that shows it works.
- **Self-check:** 2 or 3 questions for you to answer before we move on.

---

## 1. Decisions I made in this roadmap (please confirm or change)

These are the choices that shape everything else. Each has a reason, so you can defend it in an interview.

| # | Decision | Why |
|---|---|---|
| D1 | **RL action changes the congestion window (cwnd) by a multiplier**, once per monitor interval (MI), not a pacing rate. | Reno and Cubic also control a cwnd, so the comparison is fair. A cwnd is also what TCP really uses. Rate-based control (as in PCC and Aurora) is a possible later variant, and we can talk about the difference. |
| D2 | **Packet-level simulation with 1500-byte packets, and a 1 ms tick.** Each tick the link can serve `capacity * 1 ms` bits, and packets wait in a FIFO queue. | Packet counts are easy to reason about. A 1 ms tick is fine for RTTs of 10 to 200 ms. |
| D3 | **Monitor interval = 1 RTT (measured smoothed RTT or minimum RTT).** | Matches the brief and Aurora/Orca style. The agent sees the effect of its last action before it acts again. |
| D4 | **Simulator first, written from scratch.** Gymnasium wraps it. SB3 is used only to check our own DQN/PPO on toy problems. | You learn how each piece works. SB3 becomes a reference, not a black box. |
| D5 | **Windows 11 host.** Stage 1 to 4 run on native Windows Python. **Stage 5 (ns-3) needs Linux, so we will use WSL2 (Ubuntu).** | ns-3 and Mininet are Linux-first. See risk R5-1. |
| D6 | **Logging:** CSV files plus Matplotlib plots. TensorBoard is optional. | Simple, readable, and easy to inspect. |

---

## 2. Repository layout

The repo is currently empty (no commits). This is the target layout. Each folder is created in the milestone that first needs it, not all at once.

```
TCP_Congestion_Control/
├── ROADMAP.md                  # this file (M0.1)
├── LEARNING_LOG.md             # what we learned, open questions (M0.1)
├── README.md                   # how to run things (M0.1, updated per stage)
├── requirements.txt            # pinned packages (M0.2, after you approve installs)
├── tcp_sim/                    # Stage 1: simulator, baselines, metrics
│   ├── __init__.py
│   ├── packet.py               # M1.1  Packet dataclass
│   ├── clock.py                # M1.1  tick clock
│   ├── queue.py                # M1.2  drop-tail FIFO bottleneck buffer
│   ├── link.py                 # M1.3  service rate + propagation delay
│   ├── loss.py                 # M1.4  random (Bernoulli) loss
│   ├── sender.py               # M1.5  window-based sender, inflight, ACKs
│   ├── simulator.py            # M1.5 / M1.10  glues everything, multi-flow
│   ├── traces.py               # M4.2  time-varying bandwidth
│   ├── cc/
│   │   ├── __init__.py
│   │   ├── base.py             # M1.7  CongestionControl interface
│   │   ├── reno.py             # M1.7
│   │   └── cubic.py            # M1.8
│   ├── metrics.py              # M1.9  throughput, delay, loss, Jain's index
│   └── scenarios.py            # M3.1 / M4.1  named link configs
├── rl_env/                     # Stage 1 (wrapper) and Stage 2/3 use
│   ├── __init__.py
│   ├── tcp_env.py              # M1.11 Gymnasium wrapper
│   ├── features.py             # M1.12 scale-free observation features
│   └── reward.py               # M1.13 throughput - delay - loss reward
├── agents/                     # Stage 2
│   ├── __init__.py
│   ├── nets.py                 # M2.1  MLP helpers
│   ├── normalizer.py           # M2.2  running mean / std
│   ├── replay.py               # M2.2  replay buffer (DQN)
│   ├── dqn.py                  # M2.3
│   └── ppo.py                  # M2.4  (GAE in M2.5)
├── train/                      # Stage 3
│   ├── randomize.py            # M3.1  per-episode link sampling
│   ├── logging_utils.py        # M3.3  CSV logger, checkpoints
│   ├── train_ppo.py            # M3.4 / M3.5
│   └── train_dqn.py            # M3.6
├── eval/                       # Stage 4
│   ├── run_baselines.py        # M1.14 Reno / Cubic grid
│   ├── run_eval.py             # M4.3  all agents on all scenarios
│   ├── fairness.py             # M4.4
│   ├── ablations.py            # M4.5
│   └── plots.py                # M1.14 / M4.6
├── ns3/                        # Stage 5 (WSL2)
│   ├── README.md
│   └── ...                     # decided in M5.1
├── tests/                      # one test file per component
│   ├── test_queue.py           # M1.2
│   ├── test_link.py            # M1.3
│   ├── test_loss.py            # M1.4
│   ├── test_sender.py          # M1.5
│   ├── test_sim_sanity.py      # M1.6  the four physical sanity checks
│   ├── test_reno.py            # M1.7
│   ├── test_cubic.py           # M1.8
│   ├── test_metrics.py         # M1.9
│   ├── test_multiflow.py       # M1.10
│   ├── test_env.py             # M1.11 / M1.12
│   ├── test_reward.py          # M1.13
│   ├── test_nets_norm.py       # M2.1 / M2.2
│   ├── test_dqn.py             # M2.3
│   └── test_ppo.py             # M2.4 / M2.5
├── configs/                    # yaml/json: link ranges, reward weights, seeds
├── experiments/                # run outputs (git-ignored)
└── .gitignore                  # M0.1
```

### File creation order (summary)
1. `ROADMAP.md`, `LEARNING_LOG.md`, `README.md`, `.gitignore` (M0.1)
2. `requirements.txt` (M0.2, after your approval)
3. Stage 1: `packet.py` → `clock.py` → `queue.py` → `link.py` → `loss.py` → `sender.py` → `simulator.py` → `cc/base.py` → `cc/reno.py` → `cc/cubic.py` → `metrics.py` → multi-flow in `simulator.py` → `rl_env/tcp_env.py` → `rl_env/features.py` → `rl_env/reward.py` → `eval/run_baselines.py`
4. Stage 2: `agents/nets.py` → `agents/normalizer.py` → `agents/replay.py` → `agents/dqn.py` → `agents/ppo.py`
5. Stage 3: `train/randomize.py` → `train/logging_utils.py` → `train/train_ppo.py` → `train/train_dqn.py`
6. Stage 4: `scenarios.py` → `traces.py` → `eval/run_eval.py` → `eval/fairness.py` → `eval/ablations.py` → `eval/plots.py`
7. Stage 5: `ns3/` (after WSL2 is set up and approved)

---

## 3. Stage 0: Foundations (about 2 to 4 hours)

### M0.1 Project skeleton and git check
- **Goal:** The repo has the documentation files and a `.gitignore`, and we know how git works here.
- **Concepts first:**
  - `git status`, `git add`, `git commit`. A commit is a snapshot with a message.
  - `.gitignore` keeps generated files (experiment outputs, virtual environments) out of the repo.
  - Pointer: "Pro Git" book, chapters 1 and 2 (free online).
- **Build:** `ROADMAP.md` (done), `LEARNING_LOG.md` (empty template), `README.md` (one paragraph), `.gitignore` (Python and `experiments/`).
- **Test:** `git status` shows the new files. Nothing else is staged.
- **Proof:** `git status` output that you read and can explain.
- **Note:** I will not commit unless you ask. You do the `git commit` and `git push` from your own account, or ask me to run those commands.
- **Self-check:**
  1. What is the difference between "untracked" and "staged" in `git status`?
  2. Why should `experiments/` be in `.gitignore`?

### M0.2 Python environment (needs your approval)
- **Goal:** A working virtual environment with the minimal packages: NumPy, Matplotlib, pytest.
- **Concepts first:** Virtual environments (`venv`) isolate packages per project. `requirements.txt` pins versions so results are reproducible.
- **Build:** `python -m venv .venv`, then install NumPy, Matplotlib and pytest. We add PyTorch, Gymnasium and SB3 later, in Stage 2 or when needed.
- **Action:** **I will ask you before any install.**
- **Test:** `python -c "import numpy, matplotlib, pytest; print('ok')"` prints `ok`.
- **Proof:** the `ok` line and `pip freeze` saved to `requirements.txt`.
- **Self-check:**
  1. Why use a venv instead of the system Python?
  2. What does pinning a version protect you from?

### CP0: Pause
You should be able to explain: the roadmap's overall shape, the decisions in section 1, and why the repo is organized this way.

---

## 4. Stage 1: Environment and baselines (about 30 to 45 hours)

**Goal of stage:** a correct simulator with one bottleneck, multiple flows, drop-tail queueing, random loss, and Reno and Cubic baselines, plus a Gymnasium wrapper. Passing the physical sanity tests is what proves the simulator is right.

### M1.1 Packet and tick clock
- **Goal:** A `Packet` record (id, flow id, send time, size) and a clock that advances in 1 ms ticks.
- **Concepts first:**
  - **Discrete-time simulation:** the world is updated in fixed steps. Simple and deterministic, unlike an event queue.
  - Why 1 ms: small compared with RTTs of 10 to 200 ms, so the error stays small.
  - Pointer: any intro to discrete event simulation (Law & Kelton, chapter 1).
- **Build:** `packet.py` (dataclass), `clock.py` (tick counter, `now_ms`, `advance()`).
- **Test:** `tests/` has no file yet. A quick check: advancing 1000 ticks gives 1000 ms.
- **Proof:** a printed table of tick times.
- **Self-check:**
  1. Why do we use time ticks instead of an event queue here?
  2. What error does a 1 ms tick introduce, and when does it matter?

### M1.2 Drop-tail queue
- **Goal:** A FIFO buffer with a capacity in packets. When full, new packets are dropped.
- **Concepts first:**
  - **Buffer and drop-tail:** the router queues packets and drops the newest one when full. This is the signal that TCP uses for "congestion".
  - **Bandwidth-delay product (BDP):** `BDP = bandwidth * RTT_min`. Buffer sizes in the brief are multiples of BDP.
  - Pointer: Jacobson 1988 (congestion avoidance), introduction.
- **Build:** `queue.py` with `enqueue(pkt) -> bool`, `dequeue() -> pkt | None`, `len`, `drops`.
- **Test:** `tests/test_queue.py`: FIFO order; a full queue drops exactly the newest packet; drop counter is correct.
- **Proof:** pytest output (green).
- **Self-check:**
  1. Which packet is dropped when a drop-tail queue is full, and why does that matter for latency?
  2. How many packets is a 10 Mbps, 40 ms RTT link's BDP (1500-byte packets)? Show the calculation.

### M1.3 Link service and propagation delay
- **Goal:** Each tick, the link serves packets from the queue at its capacity. Served packets then travel for the one-way delay before they reach the receiver.
- **Concepts first:**
  - **Transmission (serialization) time** vs **propagation delay**. They are different things, and the sum gives latency.
  - **Throughput** is capped by bandwidth. When the queue is never empty, the link is fully used.
- **Build:** `link.py`: capacity in packets per tick (`bw_bps * 1e-3 / (8 * 1500)`, with a fractional carry so low rates work), and a delay line for propagation.
- **Test:** `tests/test_link.py`: one packet on an empty link arrives after `tx + one-way delay`. Under saturation, served packets per second equals bandwidth / packet size.
- **Proof:** printed arrival time and throughput for 10 Mbps.
- **Self-check:**
  1. Why do we need a fractional carry for packets per tick at low bandwidth?
  2. What is the RTT of a single unloaded packet, as a formula?

### M1.4 Random loss
- **Goal:** Each packet is dropped with probability `p` (0 to 5 percent) independent of congestion.
- **Concepts first:**
  - **Random (non-congestion) loss** such as wireless loss. Loss-based TCP reads it as congestion and slows down, which is a known problem that motivates BBR.
  - **Bernoulli process:** each packet independently dropped with probability `p`.
- **Build:** `loss.py`: `should_drop(rng)` using a seeded NumPy generator.
- **Test:** `tests/test_loss.py`: over 10^6 packets, the observed rate is within 0.1 percentage points of `p`. Same seed gives same drops.
- **Proof:** printed observed vs target loss.
- **Self-check:**
  1. Why does random loss hurt Reno more than it hurts the link's real capacity?
  2. Why is a fixed seed important for debugging and for fair comparisons?

### M1.5 Window-based sender (no congestion control yet)
- **Goal:** A sender with a fixed cwnd that keeps `cwnd` packets in flight, and processes ACKs.
- **Concepts first:**
  - **Congestion window (cwnd):** the number of unacknowledged packets allowed in flight.
  - **ACK clocking:** each ACK lets the sender send another packet.
  - **RTT measurement:** RTT = ACK arrival time - send time. Min RTT is the smallest seen.
- **Build:** `sender.py` (cwnd, inflight, send when `inflight < cwnd`, ACK handling, RTT samples). `simulator.py` wires sender, queue, link, loss and receiver together for one flow.
- **Test:** `tests/test_sender.py`: never more than `cwnd` in flight. ACK count equals sent count when no loss.
- **Proof:** printed log of the first 20 ticks.
- **Self-check:**
  1. What limits the sending rate of a window-based sender: cwnd or the link? Why?
  2. In ACK clocking, what happens to the sender if ACKs stop?

### CP1: Pause (after M1.5)
Explain the sender-queue-link loop end to end, out loud or in writing. I will ask you to predict the RTT for a given window before we move on.

### M1.6 Physical sanity checks (the simulator must pass these)
- **Goal:** Four automated tests that prove the simulator behaves like a real bottleneck with a fixed window.
- **Concepts first:**
  - **Three regimes for a fixed window W:**
    1. `W < BDP`: the link is underused, RTT = RTT_min.
    2. `BDP <= W <= BDP + buffer`: the link is full, a queue builds, no loss.
    3. `W > BDP + buffer`: packets are dropped.
  - These are the "knee" and "cliff" in the classic throughput-delay plot (Jain 1991 introduces the power metric).
- **Build:** `tests/test_sim_sanity.py` with four tests: (a) below BDP gives RTT_min; (b) between BDP and BDP+buffer gives full link, growing queue, no loss; (c) above gives loss; (d) a Reno sawtooth check is added in M1.7.
- **Test:** the tests themselves. Each uses a clean, known link (for example 10 Mbps, 40 ms RTT, buffer 1 BDP).
- **Proof:** pytest green, plus a plot of RTT and queue vs W.
- **Self-check:**
  1. For W = 0.5 BDP, what RTT and throughput do you expect?
  2. Why is "no loss in regime 2" true even though the queue grows?

### M1.7 Reno (AIMD)
- **Goal:** A Reno class with `on_ack`, `on_loss`, and a `cwnd` attribute. It implements slow start, congestion avoidance (additive increase), and multiplicative decrease on loss.
- **Concepts first:**
  - **AIMD:** additive increase of 1 packet per RTT, multiplicative decrease by 1/2 on loss. Chiu & Jain 1989 prove AIMD converges to fairness.
  - **Slow start:** cwnd doubles per RTT until the first loss or `ssthresh`.
  - **Sawtooth:** the classic cwnd pattern.
  - Pointer: RFC 5681 (TCP congestion control). Chiu & Jain 1989.
- **Build:** `cc/base.py` (abstract interface), `cc/reno.py`.
- **Test:** `tests/test_reno.py` for the on_ack and on_loss rules. Then the sawtooth sanity test (d) in `test_sim_sanity.py`: the cwnd oscillates between about W_max/2 and W_max.
- **Proof:** plot of cwnd vs time for one Reno flow on a 10 Mbps, 40 ms, 1 BDP link. Sawtooth visible.
- **Self-check:**
  1. Why does Reno's throughput drop after a loss to about half, not to zero?
  2. What changes in the sawtooth if the buffer doubles?

### M1.8 Cubic
- **Goal:** A Cubic class. The window follows `W(t) = C*(t - K)^3 + W_max`, with `beta = 0.7` and `C = 0.4`. Includes the TCP-friendly region.
- **Concepts first:**
  - **Cubic window function:** grows fast far from `W_max`, slow near it. Makes throughput less dependent on RTT than Reno.
  - **K:** time to return to `W_max` after a loss, `K = cbrt(W_max * (1 - beta) / C)`.
  - **Fast convergence and TCP-friendly region:** Linux Cubic adds these rules. We implement the core rules first.
  - Pointer: Ha, Rhee, Xu 2008 (Cubic paper).
- **Build:** `cc/cubic.py`.
- **Test:** `tests/test_cubic.py`: given a known `W_max` and time since loss, the window matches the formula. After a loss, cwnd becomes `beta * W_max`.
- **Proof:** plot of Cubic cwnd vs time against the formula curve (they must overlay). Then Cubic vs Reno on a high-RTT link: Cubic should use more of the link.
- **Self-check:**
  1. What does K represent, and why is it cube-root?
  2. Why does Cubic beat Reno on long-RTT links?

### M1.9 Metrics
- **Goal:** Compute throughput, utilisation, average and p95 queueing delay, loss rate, and Jain's fairness index from simulator logs.
- **Concepts first:**
  - **Utilisation** = throughput / capacity.
  - **p95 delay:** the 95th percentile, more useful than the mean because it shows bad cases.
  - **Jain's index:** `(sum x_i)^2 / (n * sum x_i^2)`, from 1/n (unfair) to 1 (fair).
  - Pointer: Jain, Chiu, Hawe 1984 (fairness index).
- **Build:** `metrics.py` as pure functions on arrays.
- **Test:** `tests/test_metrics.py` with hand-calculated values (for example Jain for [1,1] = 1, for [1,0] = 0.5).
- **Proof:** pytest green and a printed metrics table.
- **Self-check:**
  1. Why is p95 delay more informative than the mean for a congestion controller?
  2. Compute Jain's index for [3, 1].

### M1.10 Multi-flow support
- **Goal:** Several senders share one bottleneck queue. Each flow has its own cwnd and ACKs.
- **Concepts first:**
  - **Shared queue:** flows interact only through the queue (drops and queueing delay).
  - **Fairness test:** two Reno flows starting at different times should converge towards equal share.
- **Build:** `simulator.py` accepts a list of flows. Flow ids on packets. Per-flow logs.
- **Test:** `tests/test_multiflow.py`: two identical Reno flows on a shared link converge to Jain's index above 0.95 after a warm-up.
- **Proof:** plot of two cwnd curves over time, and the final Jain index.
- **Self-check:**
  1. Why does the flow that started first usually get more throughput at the start?
  2. What does the shared queue make each flow's RTT depend on?

### M1.11 Gymnasium wrapper (skeleton)
- **Goal:** `TcpEnv` with `reset()` and `step(action)` that follow the Gymnasium API. Each step runs one MI (about one RTT) and returns an observation, a reward and an info dict.
- **Concepts first:**
  - **MDP:** state, action, reward, transition. Here the state is the recent history of MI statistics.
  - **Observation and action spaces** (`gymnasium.spaces.Box`, `Discrete`).
  - **Episode:** a fixed number of MIs or a fixed time.
  - Pointer: Gymnasium docs, "Basic usage" and "Creating environments".
- **Build:** `rl_env/tcp_env.py`. For now the observation can be a placeholder and the action a multiplier of cwnd.
- **Action:** **I will ask you before installing Gymnasium.**
- **Test:** `tests/test_env.py` runs `gymnasium.utils.env_checker.check_env` and a random-action episode with no crash.
- **Proof:** `check_env` passes; a printed episode summary.
- **Self-check:**
  1. What is the difference between `terminated` and `truncated` in Gymnasium?
  2. Why does one step equal about one RTT, not one tick?

### M1.12 Observation features
- **Goal:** Scale-free features per MI: throughput ratio, latency ratio (RTT / min RTT), latency gradient, loss rate, sending ratio, previous action. Keep the last k = 10 MIs.
- **Concepts first:**
  - **Scale-free features:** ratios, not absolute values, so one policy works on 1 Mbps and on 100 Mbps links. This is the key idea of Aurora.
  - **Latency gradient:** the slope of RTT over the MI, a signal of building queues.
  - **Feature normalisation:** clipping and scaling so inputs stay in a range the net can learn.
- **Build:** `rl_env/features.py`, and hook into `tcp_env.py`.
- **Test:** `tests/test_env.py` (extended): on a synthetic MI where throughput doubles, the throughput ratio is 2.0; with no loss, loss rate is 0.
- **Proof:** a table of features for a few MIs of a Reno run.
- **Self-check:**
  1. Why is "latency ratio" better than "RTT in ms" for generalisation?
  2. What does a positive latency gradient usually mean?

### M1.13 Reward function
- **Goal:** `reward = w_t * (throughput / capacity) - w_d * (queueing delay / RTT_min) - w_l * loss_rate`, with weights in a config.
- **Concepts first:**
  - **Reward shaping:** what you reward is what you get. Maximising only throughput gives a full queue.
  - **Reward hacking:** the agent finds a loophole. Typical: keep the queue full, or collapse the rate to avoid losses.
  - **Power metric (throughput / delay):** a compact way to trade the two off, used for the frontier.
- **Build:** `rl_env/reward.py`.
- **Test:** `tests/test_reward.py`: a fully utilised, empty-queue MI gives the maximum reward; a full queue lowers it; loss lowers it.
- **Proof:** a small table of reward values for hand-picked MIs.
- **Self-check:**
  1. Name one way an agent could game a reward with only throughput.
  2. What does a higher delay weight do to the learned policy, in words?

### M1.14 Baseline evaluation grid
- **Goal:** Run Reno and Cubic over a small grid of links and save results to CSV. Plot the throughput-vs-delay points.
- **Concepts first:** A **baseline** is what makes RL results meaningful. Use the same links, seeds and metrics for everybody.
- **Build:** `eval/run_baselines.py` and `eval/plots.py`.
- **Test:** the output CSV has the expected rows (2 CCs x grid size x seeds). Rerunning with the same seed gives identical output.
- **Proof:** the throughput-vs-p95-delay plot for Reno and Cubic, on the grid.
- **Action:** **I will ask before any long run.** This grid is small, so it should be quick.
- **Self-check:**
  1. Why do you need the same seeds for every congestion controller in the comparison?
  2. Which result would surprise you on a deep buffer, and why?

### CP2: Stage 1 review (required)
You should be able to: walk through one packet's life (send, queue, link, delay, ACK), explain the four sanity tests and what they prove, and explain Reno's and Cubic's update rules. I will ask you to predict the result of one new scenario before we go on.

---

## 5. Stage 2: Build the agents, DQN and PPO (about 20 to 30 hours)

**Goal of stage:** our own DQN and PPO, each verified on small toy environments (not on TCP yet), and checked against SB3.

### M2.1 Small neural network in PyTorch
- **Goal:** An MLP that maps a feature vector to outputs, with shapes tested.
- **Concepts first:** Linear layer, activation (tanh or ReLU), forward pass, parameters, loss, gradient descent. Pointer: PyTorch "Learn the basics", chapters 1 to 3.
- **Build:** `agents/nets.py` (`mlp(in, hidden, out)`).
- **Action:** **I will ask before installing PyTorch** (large download, possibly CUDA; we check whether you have a GPU first).
- **Test:** `tests/test_nets_norm.py`: output shape is correct; a tiny net can overfit 4 points.
- **Proof:** training loss going to near zero on the 4 points.
- **Self-check:**
  1. What does `loss.backward()` compute?
  2. Why do we use a nonlinearity between layers?

### M2.2 Observation normalisation and replay buffer
- **Goal:** A running mean and std normaliser, and a replay buffer of transitions for DQN.
- **Concepts first:**
  - **Running statistics (Welford's method):** updating mean and variance one sample at a time.
  - **Experience replay:** random minibatches break the correlation between consecutive steps. Mnih et al. 2015.
- **Build:** `agents/normalizer.py`, `agents/replay.py`.
- **Test:** the normaliser matches NumPy's mean and std on random data; the replay buffer wraps around and samples are the right shape.
- **Proof:** printed comparison of normaliser vs NumPy.
- **Self-check:**
  1. Why must the normaliser be saved with the trained policy?
  2. What bias would you get if you sampled a replay buffer in order?

### M2.3 DQN
- **Goal:** Discrete-action DQN with epsilon-greedy exploration, a target network and the Bellman target `r + gamma * max_a' Q_target(s', a')`.
- **Concepts first:**
  - **Q-learning and Bellman equation.**
  - **Target network** stabilises learning.
  - **Overestimation bias** (double DQN as the fix, optional).
  - Pointer: Mnih et al. 2015 (Nature).
- **Build:** `agents/dqn.py`. Actions are the multipliers 0.7, 0.9, 1.0, 1.1, 1.3.
- **Test:** `tests/test_dqn.py`: the Bellman target is computed correctly on a hand-made transition; on a toy 1-D environment with a known best action, the agent learns it.
- **Proof:** the learned Q-values pick the known best action; a comparison with SB3 DQN on the same toy environment (similar final reward).
- **Action:** SB3 installation needs your approval.
- **Self-check:**
  1. What is the role of the target network, and what goes wrong without it?
  2. Why are the five multipliers discrete here, and what is a downside?

### M2.4 PPO (policy and value networks, clipped objective)
- **Goal:** PPO with a Gaussian policy (mean and log-std) for the continuous rate multiplier, a value network, and the clipped surrogate objective.
- **Concepts first:**
  - **Policy gradient** and the log-probability trick.
  - **Clipped objective:** `min(r * A, clip(r, 1-eps, 1+eps) * A)` limits how far the policy moves per update.
  - **Entropy bonus:** keeps exploration alive.
  - Pointer: Schulman et al. 2017 (PPO).
- **Build:** `agents/ppo.py` (policy, value, rollout buffer, update loop).
- **Test:** `tests/test_ppo.py`: the clipped loss equals a hand-calculated value on a small batch; on a toy continuous environment (for example "reach a target value") PPO learns it.
- **Proof:** learning curve on the toy environment; comparison with SB3 PPO.
- **Self-check:**
  1. What happens to the objective if the new policy's probability ratio goes beyond 1 + eps with a positive advantage?
  2. Why do we use a Gaussian policy here and not a fixed-variance one?

### M2.5 Generalised advantage estimation (GAE)
- **Goal:** Compute advantages with GAE(lambda).
- **Concepts first:**
  - **Advantage** `A = Q - V`: how much better an action was than expected.
  - **GAE:** a weighted average of n-step TD errors, controlled by lambda. Trades bias and variance.
  - Pointer: Schulman et al. 2016 (GAE).
- **Build:** a GAE function in `agents/ppo.py`.
- **Test:** `tests/test_ppo.py`: GAE on a hand-made 3-step trajectory equals the hand-calculated value. Lambda = 0 gives one-step TD; lambda = 1 gives Monte Carlo.
- **Proof:** printed table of advantages for the trajectory.
- **Self-check:**
  1. What do lambda = 0 and lambda = 1 mean in words?
  2. Why do we normalise advantages in each batch?

### CP3: Stage 2 review (required)
You should be able to write on paper the DQN target, the PPO clipped loss, and the GAE recursion, and say what each term does.

---

## 6. Stage 3: Train the agents (about 15 to 25 hours, plus compute time)

**Goal of stage:** train PPO (and DQN) on randomised TCP links, with validation, logging and checkpoints, and watch for failure modes.

### M3.1 Randomised links per episode
- **Goal:** Each episode samples bandwidth (1 to 100 Mbps), one-way delay (5 to 100 ms), buffer (0.5 to 5 BDP) and loss (0 to 5 percent).
- **Concepts first:**
  - **Domain randomisation:** training on many environments to generalise to unseen ones.
  - **Sampling in log-scale** for bandwidth and delay, because they span an order of magnitude.
- **Build:** `train/randomize.py` and the link ranges in `scenarios.py`.
- **Test:** the sampled values stay in range; histograms look as expected (log-uniform for bandwidth).
- **Proof:** histograms of sampled parameters.
- **Self-check:**
  1. Why use a log-uniform distribution for bandwidth?
  2. What could go wrong if every training episode used 10 Mbps?

### M3.2 Train, validation and out-of-range test splits
- **Goal:** Three disjoint sets of link configs: training (randomised), validation (used for checkpoint choice), and out-of-range test (for example 200 Mbps or 150 ms RTT). The test set is only used in Stage 4.
- **Concepts first:** **overfitting** to specific links. **Held-out evaluation.** Why selecting checkpoints on test data is cheating.
- **Build:** split definitions in `scenarios.py` with fixed seeds.
- **Test:** the sets don't overlap; each is reproducible from its seed.
- **Proof:** a table of set sizes and their parameter ranges.
- **Self-check:**
  1. Why must the test set not be used for choosing a checkpoint?
  2. What is the difference between "unseen link" and "out-of-range link"?

### M3.3 Logging and checkpoints
- **Goal:** Log reward, throughput, delay, loss, queue size and sending rate per episode to CSV. Save checkpoints. Keep the best checkpoint by validation reward.
- **Concepts first:** **experiment tracking**, reproducible seeds, and the difference between "last" and "best" checkpoints.
- **Build:** `train/logging_utils.py`.
- **Test:** a 10-episode dummy run writes the expected CSV columns and checkpoint files.
- **Proof:** the CSV head and the file listing.
- **Self-check:**
  1. Why log the queue size, not only the reward?
  2. Why keep the best checkpoint by validation, not by training reward?

### M3.4 PPO smoke run (small budget)
- **Goal:** Run the whole pipeline for a short budget (about 50k steps) to catch bugs before long runs.
- **Concepts first:** **smoke test** versus **full run**. Sign of a broken pipeline: flat reward, NaNs, a collapsing rate.
- **Action:** **I will ask before running it**, and tell you the expected duration.
- **Test:** no NaNs; reward changes over the run; logs written.
- **Proof:** the learning curve from the smoke run.
- **Self-check:**
  1. What would a flat reward curve tell you about where to look first?
  2. What is a NaN in a loss and what usually causes it?

### M3.5 Full PPO runs, several seeds
- **Goal:** Train PPO with 3 to 5 seeds for the full budget.
- **Concepts first:** **seed variance**. Single runs can be misleading in RL, so report the spread across seeds.
- **Action:** **I will ask before each long run**, with the expected time.
- **Watch for (during training):**
  - reward hacking: queue always full, or rate collapsing;
  - unstable training: sudden drops in reward, large gradient norms, clip fraction near 1;
  - overfitting: training reward up, validation reward down.
- **Test:** the validation reward curve of the best seed beats Cubic on the training distribution.
- **Proof:** learning curves for all seeds, with the mean and spread.
- **Self-check:**
  1. What is "clip fraction" and what does a value near 1 indicate?
  2. What would overfitting look like in the two curves?

### M3.6 DQN runs
- **Goal:** Train DQN with the same seeds and link distribution.
- **Concepts first:** comparing discrete (DQN) and continuous (PPO) actions in the same environment.
- **Action:** ask before the runs.
- **Test:** the training logs have the same columns as PPO.
- **Proof:** learning curves for DQN next to PPO.
- **Self-check:**
  1. What is the cost of discrete actions for the fine control of cwnd?
  2. Why must DQN and PPO see the same reward function for the comparison to be fair?

### M3.7 Reward-weight sweep (training side)
- **Goal:** Train several reward-weight settings to trace a throughput-vs-delay frontier.
- **Concepts first:** **Pareto frontier**: no setting is best on both goals, so we show a curve.
- **Action:** ask before the sweep (this is the most expensive step).
- **Test:** each run produces a validation point (throughput, p95 delay).
- **Proof:** a frontier plot.
- **Self-check:**
  1. What does a point to the upper-left of another mean?
  2. Why is a single "best" weight not a meaningful answer?

### CP4: Stage 3 review (required)
Explain the training loop, the randomisation, the split, and the three failure modes with the signs you would look for in the logs.

---

## 7. Stage 4: Test and compare in the simulator (about 15 to 20 hours)

**Goal of stage:** evaluate RL, Cubic and Reno under many scenarios, with fairness tests and ablations, and report results honestly.

### M4.1 Scenario definitions
- **Goal:** Named scenarios: seen links, unseen links, out-of-range links, random loss, shallow buffer (0.5 BDP), deep buffer (5 BDP), varying bandwidth (traces), multi-flow, and different RTTs sharing one link.
- **Build:** `scenarios.py` (configs only).
- **Test:** each scenario builds and runs for a short time without crashing.
- **Proof:** a scenario table (name, bw, RTT, buffer, loss, flows).
- **Self-check:**
  1. Which scenario tests generalisation, and which tests robustness?
  2. Why are deep buffers a hard case for loss-based TCP?

### M4.2 Time-varying bandwidth traces
- **Goal:** Bandwidth changes over time, as a step function and as a random walk.
- **Concepts first:** **traces** (from real networks or synthetic). Good controllers must adapt quickly.
- **Build:** `traces.py`, plus a hook in `link.py`.
- **Test:** a step trace changes the measured throughput at the step time.
- **Proof:** a plot of capacity and throughput over time.
- **Self-check:**
  1. How does a step change in capacity show up in the queue?
  2. Why is a random-walk trace harder than a step?

### M4.3 Full evaluation
- **Goal:** All agents (PPO, DQN, Reno, Cubic) on all scenarios, with several seeds, saved to CSV, with mean and confidence intervals.
- **Action:** ask before the run.
- **Test:** the CSV is complete (no missing rows).
- **Proof:** a results table and bar or scatter plots.
- **Self-check:**
  1. Why report confidence intervals and not only means?
  2. What is the difference between an in-distribution and out-of-distribution result?

### M4.4 Fairness experiments
- **Goal:** RL vs Cubic, RL vs Reno, RL vs RL, and flows with different RTTs. Measure Jain's index and each flow's share.
- **Concepts first:** **TCP-friendliness:** does the new algorithm take more than its fair share from the classic ones?
- **Test:** Jain's index computed per scenario; results match the metrics tests from M1.9.
- **Proof:** a fairness table and a plot of throughput shares.
- **Self-check:**
  1. Is high throughput for RL vs Cubic always good? Why not?
  2. What does a Jain index of 0.6 mean for two flows?

### M4.5 Ablations
- **Goal:** Remove each observation feature in turn; change the history length (k = 2, 5, 10, 20); sweep reward weights.
- **Concepts first:** an **ablation** isolates which part of the design causes the result.
- **Action:** ask before the runs.
- **Test:** each ablation has the same seeds and scenarios as the main result.
- **Proof:** an ablation table.
- **Self-check:**
  1. What is the risk of reporting ablations on the test set?
  2. Which feature do you expect to matter most, and why?

### M4.6 Final report
- **Goal:** One document (Markdown and figures in `experiments/`) with the setup, results, failure cases and limitations.
- **Build:** `eval/plots.py` final figures. A written `RESULTS.md`.
- **Test:** every figure can be regenerated by one command.
- **Proof:** the report and the figures.
- **Self-check:**
  1. What are the three biggest limitations of your simulator?
  2. Where did RL lose to Cubic, and what is your explanation?

### CP5: Stage 4 review (required)
Explain the result that surprised you most, and defend one design choice (D1 to D6) under an interview-style question.

---

## 8. Stage 5: Validation in ns-3 (about 15 to 25 hours, WSL2)

**Goal of stage:** measure the gap between our simulator and a more realistic packet simulator (ns-3), using ns3-gym to connect the trained agent.

### M5.1 WSL2 and ns-3 setup (needs your approval)
- **Goal:** Ubuntu on WSL2, ns-3 built, ns3-gym installed.
- **Concepts first:** **discrete event simulation** (ns-3 uses an event queue, unlike our ticks). ns3-gym connects Python and ns-3 through ZMQ sockets.
- **Action:** **ask first**: this is a large install and a long compile (possibly over an hour).
- **Test:** an ns-3 example runs and prints output.
- **Proof:** the example output.
- **Self-check:**
  1. What is the difference between a tick simulator and an event-driven one?
  2. What does ns3-gym send from ns-3 to Python, and what comes back?

### M5.2 Baselines in ns-3
- **Goal:** Reproduce Reno and Cubic on the same link as in our simulator.
- **Test:** throughput and delay are within a stated tolerance of our simulator's results for the same link.
- **Proof:** side-by-side table.
- **Self-check:**
  1. What differences between ns-3 TCP and our simplified TCP could explain a gap?
  2. Which of our metrics is most sensitive to packet size?

### M5.3 Trained agent in ns-3
- **Goal:** Run the PPO policy in ns-3 through ns3-gym, on the validation scenarios.
- **Test:** the agent runs without crashes; the observations match the training features (same normaliser, same feature code).
- **Proof:** results table for RL in ns-3.
- **Self-check:**
  1. Which mismatch would silently break the agent in ns-3?
  2. Why must the normaliser from training be reused?

### M5.4 Sim-to-real gap analysis
- **Goal:** Compare the sim and ns-3 results and explain the differences.
- **Test:** a written gap table for baselines and RL.
- **Proof:** the table and one plot.
- **Self-check:**
  1. If RL is good in our sim and bad in ns-3, what do you check first?
  2. What would you change in the simulator to reduce the gap?

### CP6: Stage 5 review (required)

---

## 9. Optional extras (after the MVP)

| ID | Extra | What it teaches | Rough effort |
|---|---|---|---|
| E1 | Export the policy (TorchScript or ONNX) and measure inference time per MI | deployment cost, latency budget | 3 to 5 h |
| E2 | Orca-style hybrid: Cubic does per-ACK control, RL adjusts it coarsely | combining classic and learned control | 6 to 10 h |
| E3 | Mininet validation (Linux only) | a second, real-kernel test | 8 to 12 h |
| E4 | BBR baseline (model-based, pacing and bandwidth/RTT estimates) | a stronger baseline than Cubic | 8 to 12 h |

---

## 10. Minimum viable version (MVP)

The MVP is the smallest project that answers the main question. It is done when all of the following hold:

1. **Simulator:** one bottleneck, drop-tail queue, random loss, configurable bandwidth, delay and buffer, multiple flows, and all four physical sanity tests pass.
2. **Baselines:** Reno and Cubic implemented, tested, and evaluated on the grid.
3. **One PPO agent:** our own implementation, verified on a toy environment against SB3.
4. **Training:** PPO trained on randomised links with a validation split, at least 3 seeds.
5. **Comparison:** PPO vs Cubic vs Reno on **seen** links and on **unseen** links, with throughput, p95 delay, loss and Jain's index, and a plot.

**Not in the MVP:** DQN, the reward-weight frontier, ablations, fairness experiments, traces, ns-3 and all extras. They come next, in this order: DQN (M2.3, M3.6), fairness (M4.4), ablations (M4.5), ns-3 (Stage 5), extras.

---

## 11. Effort estimates

| Stage | Hands-on hours | Compute (CPU time, rough) | Notes |
|---|---|---|---|
| Stage 0: Foundations | 2 to 4 | none | |
| Stage 1: Environment and baselines | 30 to 45 | minutes | most of the learning happens here |
| Stage 2: DQN and PPO | 20 to 30 | minutes on toy problems | |
| Stage 3: Training | 15 to 25 | several hours (PPO and DQN, seeds, sweep) | GPU optional; CPU is probably enough |
| Stage 4: Evaluation | 15 to 20 | 1 to 3 hours | |
| Stage 5: ns-3 | 15 to 25 | compile can take an hour | WSL2 setup is the main risk |
| **Total (MVP: stages 0 to 4, PPO only)** | **about 70 to 100** | | |
| **Total (all stages)** | **about 100 to 150** | | |

Estimates are rough. They depend on how much time you spend on each self-check.

---

## 12. Risks per stage, and how we catch them early

| ID | Stage | Risk | Early signal | How we detect it |
|---|---|---|---|---|
| R1-1 | 1 | ACK timing off by one tick, so RTT is wrong | sanity test (a) fails | M1.6 tests with analytic RTT |
| R1-2 | 1 | queue accounting bug (packets counted twice or lost) | packets in = out + queue + drops fails | conservation test in `test_queue.py` |
| R1-3 | 1 | Cubic formula implemented wrong | Cubic curve does not overlay the formula | M1.8 plot check |
| R1-4 | 1 | 1 ms tick error at high bandwidth or short RTT | RTT samples quantised | check with RTT 5 ms and 100 Mbps |
| R2-1 | 2 | policy gradient sign or log-prob bug | toy env does not learn | M2.4 toy test vs SB3 |
| R2-2 | 2 | DQN target not detached or target net not updated | Q-values explode | Bellman unit test, loss curve |
| R3-1 | 3 | reward hacking (full queue, collapsing rate) | queue at buffer limit, rate near zero | logs in M3.3 (queue and rate columns) |
| R3-2 | 3 | overfitting to training links | train reward up, validation down | M3.2 split and M3.5 curves |
| R3-3 | 3 | unstable training | reward cliffs, large grad norms, clip fraction near 1 | logged each update |
| R4-1 | 4 | unfair comparison (different cwnd limits, action scale, seeds) | baselines differ on a fixed link | M1.14 reproducibility test, audited configs |
| R4-2 | 4 | test set used for tuning | results too good on test | split rule in M3.2 |
| R5-1 | 5 | ns-3 on Windows is not possible natively | install fails | use WSL2 (decision D5) |
| R5-2 | 5 | ns-3 differs from our sim (packet sizes, TCP details) | baselines disagree | M5.2 tolerance table |
| R5-3 | 5 | observation mismatch between training and ns-3 | RL behaves randomly in ns-3 | same feature code and normaliser (M5.3) |

---

## 13. Reference papers (to verify)

I wrote these from memory; I will check each one against its source before we rely on it. My current understanding of venues and years:

- Jacobson, 1988. Congestion avoidance and control. ACM SIGCOMM. (Verify.)
- Chiu & Jain, 1989. Analysis of the increase and decrease algorithms for congestion avoidance. Computer Networks and ISDN Systems. (Verify.)
- Ha, Rhee, Xu, 2008. CUBIC: a new TCP-friendly high-speed TCP variant. ACM SIGOPS Operating Systems Review. (Verify.)
- Cardwell et al., 2016. BBR: congestion-based congestion control. ACM Queue. (Verify.)
- Winstein & Balakrishnan, 2013. TCP ex Machina (Remy). ACM SIGCOMM. (Verify.)
- Dong et al., 2015. PCC: Re-architecting congestion control for consistent high performance. USENIX NSDI. (Verify: I believe this is NSDI 2015, not 2015 SIGCOMM.)
- Dong et al., 2018. PCC Vivace: online-learning congestion control. USENIX NSDI. (Verify.)
- Yan et al., 2018. Pantheon: the training ground for Internet congestion-control research. USENIX ATC. Indigo is in the same line of work. (Verify.)
- Jay et al., 2019. A deep reinforcement learning perspective on Internet congestion control (Aurora). ICML. (Verify.) This is the closest prior work to this project.
- Abbasloo et al., 2020. Classic meets modern: a practical learning-based congestion control for the Internet (Orca). ACM SIGCOMM. (Verify.)
- Xia et al., 2022. Genet: automatic curriculum generation for learning adaptation in networking. ACM SIGCOMM. (Verify.)
- Mnih et al., 2015. Human-level control through deep reinforcement learning (DQN). Nature. (Verify.)
- Schulman et al., 2017. Proximal policy optimization algorithms (PPO). arXiv. (Verify.)

---

## 14. Open questions for you

1. **Action type (decision D1):** Do you accept cwnd multipliers as the RL action, to match Reno and Cubic? Or do you want a pacing rate?
2. **Packet size and tick (D2):** OK with 1500-byte packets and a 1 ms tick?
3. **ns-3 on Windows (D5):** OK to use WSL2 (Ubuntu) for Stage 5 only? Stages 1 to 4 stay on native Windows.
4. **Hardware:** Do you have an NVIDIA GPU? If not, we use CPU, which is probably fine for this size.
5. **Logging (D6):** CSV plus Matplotlib, or do you also want TensorBoard?
6. **Paper details:** Do you want me to verify every reference now (with web search), or as each one comes up in its milestone?
7. **Pace:** Do you want to go through each milestone with a self-check before we start the next, or batch two small milestones when they are closely related? (My default is one at a time, as you asked.)

---

## 15. Next step

When you approve this roadmap and answer the questions above (or say the defaults are fine), reply **"start"**. Then I will do Stage 0, M0.1 first, and stop for your review before anything else.
