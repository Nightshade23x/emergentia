import argparse
import json

from .model import WorldConfig
from .policies import RandomPolicy
from .world import World


def main():
    parser = argparse.ArgumentParser(description="Emergentia artificial society simulation")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--agents", type=int, default=20)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--height", type=int, default=24)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--speed", type=int, default=10, help="Viewer ticks per second")
    parser.add_argument("--render", action="store_true", help="Open live viewer; runs until closed")
    args = parser.parse_args()
    if args.steps < 0 or not 1 <= args.speed <= 120:
        parser.error("Steps must be nonnegative and speed must be between 1 and 120")
    try:
        config = WorldConfig(width=args.width, height=args.height, population=args.agents, seed=args.seed)
    except ValueError as exc:
        parser.error(str(exc))
    world = World(config)
    policy = RandomPolicy(args.seed + 1)
    if args.render:
        from .viewer import run_viewer
        run_viewer(world, policy, args.speed)
    else:
        for _ in range(args.steps):
            world.step(policy.actions(world.agents))
    print(json.dumps({"seed": args.seed, "policy": "random", **world.metrics()}, indent=2))


if __name__ == "__main__":
    main()
