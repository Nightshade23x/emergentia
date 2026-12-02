import argparse
import json

from .model import WorldConfig
from .policies import RandomPolicy, SurvivalPolicy
from .world import World
from .scenarios import SCENARIOS, scenario_config


def main():
    parser = argparse.ArgumentParser(description="Emergentia artificial society simulation")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--agents", type=int, default=20)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--height", type=int, default=24)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--speed", type=int, default=10, help="Viewer ticks per second")
    parser.add_argument("--render", action="store_true", help="Open live viewer; runs until closed")
    parser.add_argument("--policy", choices=["random", "survival", "neural"], default="random")
    parser.add_argument("--checkpoint")
    parser.add_argument("--greedy", action="store_true", help="Use most probable neural action instead of sampling")
    parser.add_argument("--no-survival", action="store_true", help="Disable survival mechanics for Phase 1 compatibility")
    parser.add_argument("--scenario", choices=SCENARIOS, default="standard", help="Crowded doubles --agents")
    args = parser.parse_args()
    if args.no_survival and args.policy != "random":
        parser.error("This policy requires survival mechanics")
    if args.steps < 0 or not 1 <= args.speed <= 120:
        parser.error("Steps must be nonnegative and speed must be between 1 and 120")
    try:
        config = scenario_config(args.scenario, WorldConfig(width=args.width, height=args.height, population=args.agents, seed=args.seed, survival=not args.no_survival))
    except ValueError as exc:
        parser.error(str(exc))
    world = World(config)
    if args.policy == "neural":
        if not args.checkpoint:
            parser.error("--policy neural requires --checkpoint")
        import torch
        from .neural import NeuralPolicy, load_checkpoint
        torch.set_num_threads(1)
        policy = NeuralPolicy(load_checkpoint(args.checkpoint), args.seed + 1, args.greedy)
    else:
        policy = (RandomPolicy if args.policy == "random" else SurvivalPolicy)(args.seed + 1)
    if args.render:
        from .viewer import run_viewer
        run_viewer(world, policy, args.speed)
    else:
        for _ in range(args.steps):
            world.step(policy.choose_actions(world))
    print(json.dumps({"seed": args.seed, "policy": args.policy, "scenario": args.scenario, **world.metrics()}, indent=2))


if __name__ == "__main__":
    main()
