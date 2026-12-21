# TCP Congestion Control with Reinforcement Learning

A learning-first project. We build a simple TCP-like simulator, implement Reno and Cubic as baselines, and train RL agents (DQN and PPO) to control the congestion window. The goal is to compare the agents against Reno and Cubic, and to understand every design choice.

Status: **Stage 0 (foundations).** No simulator code yet.

See [ROADMAP.md](ROADMAP.md) for the full plan and [LEARNING_LOG.md](LEARNING_LOG.md) for what we have learned so far.

## Setup (added in M0.2)

Requires Python 3.12. From the project folder in PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Check it works:

```powershell
python -c "import numpy, matplotlib, pytest; print('ok')"
```
