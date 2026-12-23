"""Train the graph policy with REINFORCE and a multi-start (POMO) baseline.

For each instance the policy builds one tour starting from every node.
The baseline for a rollout is the mean length of all rollouts on the same
instance, so the advantage is
    tour_length - mean(tour_lengths of the same instance)
and the policy is pushed towards starts/decisions that beat its own average
(Kwon et al. 2020, "POMO: Policy Optimization with Multiple Optima").
This needs no separate critic network and no second greedy rollout.

Training saves a checkpoint regularly and can resume, so it survives
interruptions:
    python src/train.py --steps 1500            # start
    python src/train.py --steps 1500 --resume   # continue where it stopped
"""
import argparse
import csv
import time
from pathlib import Path

import torch

from env import generate_instances, tour_length
from model import GraphRoutingPolicy


def validate(policy, val):
    """Greedy multi-start decoding; keep the best start per instance."""
    policy.eval()
    with torch.no_grad():
        tours, _ = policy.multi_start(val, greedy=True)
        B, n, _ = tours.shape
        lens = tour_length(val.repeat_interleave(n, dim=0), tours.view(B * n, n)).view(B, n)
    policy.train()
    return lens.min(dim=1).values.mean().item()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--nodes", type=int, default=20)
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--batch", type=int, default=32, help="instances per step (x nodes rollouts)")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--save-every", type=int, default=100)
    p.add_argument("--max-minutes", type=float, default=0, help="stop and save after this long (0 = no limit)")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="checkpoints/policy.pt")
    p.add_argument("--log", default="results/training_log.csv")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    policy = GraphRoutingPolicy(dim=args.dim)
    opt = torch.optim.Adam(policy.parameters(), lr=args.lr)
    start_step, elapsed_before = 1, 0.0
    if args.resume and Path(args.out).exists():
        ckpt = torch.load(args.out, weights_only=False)
        policy.load_state_dict(ckpt["state_dict"])
        opt.load_state_dict(ckpt["optimizer"])
        start_step, elapsed_before = ckpt["step"] + 1, ckpt["seconds"]
        print(f"resumed from step {ckpt['step']}")

    val = generate_instances(256, args.nodes, seed=999)    # fixed validation set
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.log).parent.mkdir(parents=True, exist_ok=True)
    new_log = not (args.resume and Path(args.log).exists())
    t0 = time.time()

    def save(step):
        torch.save({"state_dict": policy.state_dict(), "optimizer": opt.state_dict(),
                    "step": step, "seconds": elapsed_before + time.time() - t0,
                    "args": vars(args)}, args.out)

    with open(args.log, "w" if new_log else "a", newline="") as f:
        writer = csv.writer(f)
        if new_log:
            writer.writerow(["step", "train_mean_len", "val_best_start_len", "seconds"])
        step = start_step - 1
        for step in range(start_step, args.steps + 1):
            coords = generate_instances(args.batch, args.nodes)
            tours, logp = policy.multi_start(coords, greedy=False)
            B, n, _ = tours.shape
            lens = tour_length(coords.repeat_interleave(n, dim=0), tours.view(B * n, n)).view(B, n)
            advantage = lens - lens.mean(dim=1, keepdim=True)
            loss = (advantage.detach() * logp).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()

            if step % args.eval_every == 0 or step == 1:
                vlen = validate(policy, val)
                secs = elapsed_before + time.time() - t0
                writer.writerow([step, round(lens.mean().item(), 4), round(vlen, 4), round(secs, 1)])
                f.flush()
                print(f"step {step:5d} | train {lens.mean():.3f} | val best-start {vlen:.3f} | {secs:6.0f}s", flush=True)
            if step % args.save_every == 0:
                save(step)
            if args.max_minutes and time.time() - t0 > args.max_minutes * 60:
                break
        save(step)
        print("saved", args.out, "at step", step)


if __name__ == "__main__":
    main()
