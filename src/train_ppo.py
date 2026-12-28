"""On-policy clipped PPO, two decision types, one finite-horizon return."""
import argparse
import csv
from pathlib import Path

import torch
from torch import nn
from torch.distributions import Categorical
import numpy as np

from rl_env import Episodes, end_reward, timing_cost
from rl_policy import TIMING_FEATURES, LATERAL_FEATURES, OFFSETS, WEIGHTS


def mlp(inputs, outputs):
    return nn.Sequential(nn.Linear(inputs, 48), nn.Tanh(), nn.Linear(48, 48),
                         nn.Tanh(), nn.Linear(48, outputs))


class Agent(nn.Module):
    def __init__(self, timing):
        super().__init__()
        self.timing = timing
        self.policy = mlp(TIMING_FEATURES, 1) if timing else mlp(LATERAL_FEATURES, 7)
        self.value = mlp(7*TIMING_FEATURES if timing else LATERAL_FEATURES, 1)
        nn.init.orthogonal_(self.policy[-1].weight, .01)
        nn.init.zeros_(self.policy[-1].bias)

    def forward(self, x):
        logits = self.policy(x)
        if self.timing:
            logits = logits.squeeze(-1)
        return Categorical(logits=logits), self.value(x.flatten(1)).squeeze(1)


@torch.no_grad()
def act(agent, obs, greedy):
    x = torch.from_numpy(obs)
    dist, value = agent(x)
    action = dist.logits.argmax(1) if greedy else dist.sample()
    return x, action, dist.log_prob(action), value


def rollout(env, agents, ids, greedy=False):
    # Every trajectory begins with a categorical arrival choice.
    first = act(agents[0], env.timing[ids], greedy)
    times = first[1].numpy()
    margins = env.automatic[ids, times].copy()
    first_reward = -timing_cost(times)
    # Only episodes without a verified periodic forecast have learned lateral actions.
    active = ~env.verified[ids]
    first_reward[~active] += end_reward(margins[~active])
    env.begin(ids[active], times[active])
    steps, rewards = [], []
    for tick in range(7):
        step = act(agents[1], env.obs(tick), greedy)
        steps.append(step)
        rewards.append(env.step(tick, step[1].numpy()))
    margins[active] = env.margin
    rewards[-1] += end_reward(env.margin)
    returns = first_reward.copy()
    returns[active] += np.sum(rewards, axis=0)
    if greedy:
        return returns.mean(), margins, times

    # GAE with gamma=1 for the bounded episode. Terminal states bootstrap from zero.
    next_value = advantage = 0.
    advantages = []
    for step, reward in zip(reversed(steps), reversed(rewards)):
        delta = torch.tensor(reward, dtype=torch.float32) + next_value - step[3]
        advantage = delta + .95*advantage
        advantages.append(advantage)
        next_value = step[3]
    initial = torch.tensor(first_reward, dtype=torch.float32) - first[3]
    initial[active] += next_value + .95*advantage
    lateral = tuple(torch.cat(columns) for columns in zip(*steps))
    return [(first, initial), (lateral, torch.cat(advantages[::-1]))]


def optimize(agent, optimizer, batch, entropy_weight):
    (obs, actions, old_logp, old_value), adv = batch
    targets = old_value + adv
    adv = (adv-adv.mean()) / (adv.std()+1e-8)
    clipped = []
    for _ in range(4):
        for ix in torch.randperm(len(adv)).split(512):
            dist, values = agent(obs[ix])
            ratio = (dist.log_prob(actions[ix]) - old_logp[ix]).exp()
            objective = torch.minimum(ratio*adv[ix], ratio.clamp(.8, 1.2)*adv[ix])
            loss = (-objective.mean() + .5*((values-targets[ix])**2).mean()
                    - entropy_weight*dist.entropy().mean())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(agent.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            clipped.append(float(((ratio-1).abs() > .2).float().mean()))
    return np.mean(clipped)


def export(agents, path, seed, iteration):
    params = {f"{name}.{key}": tensor.numpy() for name, agent in zip(("timing", "lateral"), agents)
              for key, tensor in agent.policy.state_dict().items()}
    np.savez(path, shifts=OFFSETS, seed=seed, iteration=iteration, **params)


def train(out, updates, seed):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    env = Episodes()
    split = len(env.verified)-1500
    if split < 1000:
        raise ValueError("Generate the scenario bank with rl_env.py first")
    validation = np.arange(split, len(env.verified))
    agents = [Agent(True), Agent(False)]
    optimizers = [torch.optim.Adam(a.parameters(), lr=.0015, eps=1e-5) for a in agents]
    out.mkdir(exist_ok=True, parents=True)
    best = -np.inf
    clip = [0., 0.]
    with (out / "learning.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["update","validation_return","mean_margin_cm","p05_cm","positive_fraction",
                         "irregular_mean_cm","timing_clip","lateral_clip","action_counts"])
        for it in range(updates+1):
            if it % 10 == 0 or it == updates:
                score, m, a = rollout(env, agents, validation, True)
                counts = np.bincount(a, minlength=7)
                row = [it,score,m.mean()*100,np.percentile(m,5)*100,(m>0).mean(),
                       m[~env.verified[validation]].mean()*100,*clip]
                print(*(round(float(v),4) for v in row), counts, flush=True)
                writer.writerow([*row, " ".join(map(str,counts))])
                f.flush()
                if score > best:
                    best = score
                    export(agents, out/"actor.npz", seed, it)
            if it == updates:
                break
            # Contexts may repeat, actions and old log probabilities must be fresh.
            batches = rollout(env, agents, rng.integers(0, split, size=512))
            for i in range(2):
                optimizers[i].param_groups[0]["lr"] = .0015*(1-.85*it/updates)
                clip[i] = optimize(agents[i], optimizers[i], batches[i], .015*(1-it/updates)+.002)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=WEIGHTS.parent / "rerun",
                        help="Keep the deployed actor and its evaluation logs intact by default")
    parser.add_argument("--updates", type=int, default=300)
    parser.add_argument("--seed", type=int, default=817)
    opt = parser.parse_args()
    train(opt.out, opt.updates, opt.seed)
