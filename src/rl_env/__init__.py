"""rl_env: a custom GridWorld reinforcement learning environment package.

Registers the environment with Gymnasium so it can be created with
``gymnasium.make("rl_env/GridWorld-v0")``.
"""

from gymnasium.envs.registration import register

from rl_env.envs.grid_world import GridWorldEnv

register(
    id="rl_env/GridWorld-v0",
    entry_point="rl_env.envs.grid_world:GridWorldEnv",
    max_episode_steps=200,
)

# Business-framed alias: identical dynamics, defaults tuned for a warehouse /
# last-mile routing narrative (procedural, fully observable, obstacle-rich).
register(
    id="rl_env/WarehouseRouting-v0",
    entry_point="rl_env.envs.grid_world:GridWorldEnv",
    max_episode_steps=200,
    kwargs={
        "size": 8,
        "observation_mode": "grid",
        "randomize": True,
        "n_obstacles": 8,
        "randomize_goal": True,
        "min_path_length": 4,
    },
)

# Stochastic variant: actions "slip" with some probability (icy floors / drift).
register(
    id="rl_env/WindyGridWorld-v0",
    entry_point="rl_env.envs.grid_world:GridWorldEnv",
    max_episode_steps=200,
    kwargs={"slip_prob": 0.2},
)

__all__ = ["GridWorldEnv"]

register(
    id="rl_env/CooperativeNavigation-v0",
    entry_point="rl_env.envs.cooperative_navigation:CooperativeNavigationEnv",
)
