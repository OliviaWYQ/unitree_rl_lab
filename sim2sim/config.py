"""Configuration for the lightweight MuJoCo sim2sim runner."""

import os


SIM2SIM_DIR = os.path.dirname(os.path.abspath(__file__))
ASSETS_DIR = os.path.join(SIM2SIM_DIR, "assets")
TRAIN_RUN_DIR = (
    "/home/star/projects/unitree_rl_lab/logs/rsl_rl/"
    "unitree_g1_29dof_velocity_rough/2026-09-04_11-16-57_hfix2"
)

# ROBOT_SCENE = os.path.join(ASSETS_DIR, "scene_flat.xml")
ROBOT_SCENE = os.path.join(ASSETS_DIR, "scene_rough.xml")

RAYCASTER_PLUGIN_LIBRARY = "/home/star/mujoco_src/build_381/lib/libsensor_raycaster.so"

POLICY_PATH = os.path.join(TRAIN_RUN_DIR, "model_62797.pt")
# POLICY_PATH = os.path.join(TRAIN_RUN_DIR, "exported", "policy.pt")
DEPLOY_CONFIG = os.path.join(TRAIN_RUN_DIR, "params", "deploy.yaml")

SIM_DT = 0.002
DECIMATION = 10
DEVICE = "cpu"

HEIGHT_SCANNER_SENSOR_NAME = "height_scanner"
HEIGHT_SCANNER_CAMERA_NAME = "height_scanner_camera"
HEIGHT_SCANNER_OFFSET = 0.5
HEIGHT_SCANNER_CLIP = (-1.0, 5.0)
HEIGHT_SCANNER_FLIP_Y_FOR_ISAACLAB_ORDER = True

DRAW_HEIGHT_SCANNER_POINTS = True
HEIGHT_SCANNER_POINT_RADIUS = 0.02
HEIGHT_SCANNER_POINT_RGBA = (1.0, 0.05, 0.05, 1.0)

VIEWER_LOOKAT = (7.0, 0.0, 0.4)
VIEWER_DISTANCE = 25.0
VIEWER_AZIMUTH = 0.0
VIEWER_ELEVATION = -45.0

USE_SECONDARY_IMU = False

INIT_BASE_POS = (-4.0, 0.0, 0.8)
INIT_BASE_QUAT_WXYZ = (1.0, 0.0, 0.0, 0.0)

# 出生点预设（viewer 中按数字键 1..N 重置到对应位置）:
# (x, y, z) + (qw, qx, qy, qz)。场景地形沿 +x 排布: 平地 | 台阶金字塔(0,0) | 乱石阵(6,0) | 坡面(12,0) | 崎岖地(18,0)
# 注意: stairs 放在金字塔顶部平台(0.75x0.75m, 顶面 z=0.8), 出生即站在台阶上,
# 往任意方向走就是下台阶; 若直接出生在台阶边缘会摔倒(训练只见过平地出生)。
SPAWN_PRESETS = (
    ("flat",   (-4.0, 0.0, 0.80), (1.0, 0.0, 0.0, 0.0)),
    ("stairs", ( 0.0, 0.0, 1.60), (1.0, 0.0, 0.0, 0.0)),
    ("boxes",  ( 3.6, 0.0, 0.90), (1.0, 0.0, 0.0, 0.0)),
    ("slope",  (10.0, 0.0, 1.00), (1.0, 0.0, 0.0, 0.0)),
    ("rough",  (16.0, 0.0, 0.95), (1.0, 0.0, 0.0, 0.0)),
)

COMMAND_STEP = (0.2, 0.1, 0.5)
COMMAND_RANGES = {
    "lin_vel_x": (-0.5, 1.0),
    "lin_vel_y": (-0.3, 0.3),
    "ang_vel_z": (-0.2, 0.2),
}
