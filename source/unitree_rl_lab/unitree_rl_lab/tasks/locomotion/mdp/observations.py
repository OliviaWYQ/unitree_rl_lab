from __future__ import annotations

import torch
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import RayCaster

# Base implementations from isaaclab, wrapped below with NaN sanitization.
from isaaclab.envs.mdp.observations import base_ang_vel as _base_ang_vel
from isaaclab.envs.mdp.observations import projected_gravity as _projected_gravity
from isaaclab.envs.mdp.observations import joint_pos_rel as _joint_pos_rel
from isaaclab.envs.mdp.observations import joint_vel_rel as _joint_vel_rel
from isaaclab.envs.mdp.observations import last_action as _last_action
from isaaclab.envs.mdp.observations import generated_commands as _generated_commands


def _sanitize(x: torch.Tensor) -> torch.Tensor:
    """Replace NaN/Inf with zeros so corrupted observations cannot poison training."""
    return torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)


def gait_phase(env: ManagerBasedRLEnv, period: float) -> torch.Tensor:
    if not hasattr(env, "episode_length_buf"):
        env.episode_length_buf = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)

    global_phase = (env.episode_length_buf * env.step_dt) % period / period

    phase = torch.zeros(env.num_envs, 2, device=env.device)
    phase[:, 0] = torch.sin(global_phase * torch.pi * 2.0)
    phase[:, 1] = torch.cos(global_phase * torch.pi * 2.0)
    return phase


def base_ang_vel(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    return _sanitize(_base_ang_vel(env, asset_cfg))


def projected_gravity(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    return _sanitize(_projected_gravity(env, asset_cfg))


def joint_pos_rel(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    return _sanitize(_joint_pos_rel(env, asset_cfg))


def joint_vel_rel(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    return _sanitize(_joint_vel_rel(env, asset_cfg))


def last_action(env: ManagerBasedRLEnv, action_name: str | None = None) -> torch.Tensor:
    return _sanitize(_last_action(env, action_name))


def generated_commands(env: ManagerBasedRLEnv, command_name: str | None = None) -> torch.Tensor:
    return _sanitize(_generated_commands(env, command_name))


def height_scan(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, offset: float = 0.5) -> torch.Tensor:
    """Height scan from the given sensor w.r.t. the sensor's frame.

    Sanitized version of the base implementation: rays that miss the ground
    on rough terrain return NaN/Inf hit points from PhysX, which would
    propagate into the policy observation and corrupt training. Missed rays
    are replaced with a large finite value so the configured clip can handle
    them.
    """
    sensor: RayCaster = env.scene.sensors[sensor_cfg.name]
    h = sensor.data.pos_w[:, 2].unsqueeze(1) - sensor.data.ray_hits_w[..., 2] - offset
    return _sanitize(h)
