from .model import Resource, Terrain
from .policies import RandomPolicy, SurvivalPolicy
from .world import World

COLORS = {
    Terrain.GRASS: (43, 74, 57),
    Terrain.FOREST: (31, 99, 68),
    Terrain.ROCK: (104, 110, 117),
    Terrain.WATER: (37, 76, 115),
}
RESOURCE_COLORS = {
    Resource.FOOD: (229, 193, 81),
    Resource.WOOD: (156, 107, 66),
    Resource.STONE: (205, 215, 225),
}


def run_viewer(world: World, policy, steps_per_second: int) -> None:
    try:
        import pygame
    except ImportError as exc:
        raise SystemExit('Install the viewer with: python -m pip install -e ".[view]"') from exc
    pygame.init()
    try:
        cell = max(6, min(25, 1000 // world.config.width, 650 // world.config.height))
        map_w = world.config.width * cell
        map_h = world.config.height * cell
        panel_w = 260
        screen = pygame.display.set_mode((map_w + panel_w, max(map_h, 620)))
        pygame.display.set_caption("Emergentia | Phase 4 - Resource laboratory")
        font = pygame.font.SysFont("consolas", 16)
        heading = pygame.font.SysFont("consolas", 22, bold=True)
        clock = pygame.time.Clock()
        selected = None
        paused = False
        accumulator = 0.0
        running = True
        while running:
            dt = min(clock.tick(60) / 1000, 0.25)
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_SPACE:
                        paused = not paused
                        accumulator = 0.0
                    elif event.key == pygame.K_n and paused:
                        world.step(policy.choose_actions(world))
                    elif event.key in (pygame.K_UP, pygame.K_RIGHT):
                        steps_per_second = min(120, steps_per_second + 5)
                    elif event.key in (pygame.K_DOWN, pygame.K_LEFT):
                        steps_per_second = max(1, steps_per_second - 5)
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    x, y = event.pos
                    target = (x // cell, y // cell)
                    selected = next((a.id for a in world.agents.values() if a.position == target), None)
            if not running:
                break
            if not paused:
                accumulator += dt * steps_per_second
                while accumulator >= 1:
                    world.step(policy.choose_actions(world))
                    accumulator -= 1
            screen.fill((17, 24, 31))
            for (x, y), tile in world.tiles.items():
                rect = pygame.Rect(x * cell, y * cell, cell, cell)
                pygame.draw.rect(screen, COLORS[tile.terrain], rect)
                pygame.draw.rect(screen, (24, 40, 35), rect, 1)
                if tile.resource is not None and tile.quantity:
                    radius = max(1, int((cell / 3) * tile.quantity / tile.capacity))
                    pygame.draw.circle(screen, RESOURCE_COLORS[tile.resource], rect.center, radius)
            for a in world.agents.values():
                x, y = a.position
                center = (x * cell + cell // 2, y * cell + cell // 2)
                radius = max(2, cell // 3)
                color = (92, 178, 248) if a.health >= 70 else (255, 170, 55) if a.health >= 35 else (240, 75, 75)
                pygame.draw.circle(screen, color, center, radius)
                if selected == a.id:
                    pygame.draw.circle(screen, (255, 255, 255), center, radius + 2, 2)
            def text_line(text, y, color=(218, 228, 238), big=False):
                screen.blit((heading if big else font).render(text, True, color), (map_w + 12, y))
            metrics = world.metrics()
            text_line("EMERGENTIA", 10, big=True)
            text_line("Random baseline" if isinstance(policy, RandomPolicy) else "Survival benchmark" if isinstance(policy, SurvivalPolicy) else "Neural policy", 39)
            text_line(f"Tick: {world.tick}", 65)
            text_line(f"Population: {metrics['population']}", 85)
            text_line(f"Speed: {steps_per_second}/s", 105)
            text_line("EXTINCT" if not world.agents else "PAUSED" if paused else "RUNNING", 125, (229, 193, 81))
            for i, r in enumerate(Resource):
                text_line(f"{r.value.title()}: {metrics['agent_inventory'][r.value]}", 155 + i * 20, RESOURCE_COLORS[r])
            text_line(f"Deaths: {metrics['deaths']}", 225)
            text_line(f"Food eaten: {metrics['total_consumed_food']}", 245)
            for i, key in enumerate(("mean_health", "mean_hunger", "mean_energy")):
                text_line(f"{key[5:].title()} avg: {metrics[key]}", 265 + 20*i)
            waste=metrics["food_waste_fraction"]
            text_line(f"Waste: {waste:.1%}" if waste is not None else "Waste: N/A", 325)
            text_line(f"Season: {metrics['season']}", 345)
            text_line(f"World food: {metrics['world_resources']['food']}", 365)
            text_line("Space pause | N step", 395)
            text_line("Arrows change speed", 415)
            text_line("Click an agent", 435)
            if selected in world.agents:
                a = world.agents[selected]
                text_line(f"Agent {a.id} at {a.position}", 462)
                text_line(" / ".join(f"{r.value[0].upper()}:{a.inventory[r]}" for r in Resource), 482)
                text_line(f"Health: {a.health}  Age: {a.age}", 502)
                text_line(f"Hunger: {a.hunger}", 522)
                text_line(f"Energy: {a.energy}", 542)
            elif selected is not None:
                text_line(f"Agent {selected}: deceased", 462)
            pygame.display.flip()
    finally:
        pygame.quit()
