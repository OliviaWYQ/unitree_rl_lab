import mujoco
import mujoco.viewer
import numpy as np

import config


class HeightScanner:
    def __init__(self, model, data, sensor_name: str, camera_name: str):
        self.model = model
        self.data = data
        self.sensor_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_SENSOR, sensor_name
        )
        if self.sensor_id < 0:
            raise ValueError(f"Sensor '{sensor_name}' not found")
        self.camera_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name
        )
        if self.camera_id < 0:
            raise ValueError(f"Camera '{camera_name}' not found")

        self.sensor_adr = int(model.sensor_adr[self.sensor_id])
        self.sensor_dim = int(model.sensor_dim[self.sensor_id])
        self.pos_w_start = 0
        self.pos_w_size = self.sensor_dim
        self.h_ray_num = 0
        self.v_ray_num = 0
        self._refresh_plugin_info()
        if self.h_ray_num <= 0 or self.v_ray_num <= 0:
            self.h_ray_num = int(round(self.pos_w_size / 3))
            self.v_ray_num = 1

        expected_size = self.h_ray_num * self.v_ray_num * 3
        if self.pos_w_size != expected_size:
            raise ValueError(
                "Height scanner pos_w size mismatch: "
                f"got {self.pos_w_size}, expected {expected_size}"
            )

        self.height_scan = np.zeros(self.h_ray_num * self.v_ray_num, dtype=np.float32)
        self.hit_positions = np.full(
            (self.h_ray_num * self.v_ray_num, 3), np.nan, dtype=np.float64
        )

    def _refresh_plugin_info(self):
        sensor_plugin_id = int(self.model.sensor_plugin[self.sensor_id])
        if sensor_plugin_id < 0:
            return
        state_idx = int(self.model.plugin_stateadr[sensor_plugin_id])
        state_num = int(self.model.plugin_statenum[sensor_plugin_id])
        if state_idx < 0 or state_num < 4:
            return
        h_ray_num = int(self.data.plugin_state[state_idx])
        v_ray_num = int(self.data.plugin_state[state_idx + 1])
        if h_ray_num > 0 and v_ray_num > 0:
            self.h_ray_num = h_ray_num
            self.v_ray_num = v_ray_num
        self.pos_w_start = int(self.data.plugin_state[state_idx + 2])
        self.pos_w_size = int(self.data.plugin_state[state_idx + 3])

    def update(self) -> np.ndarray:
        start = self.sensor_adr + self.pos_w_start
        end = start + self.pos_w_size
        pos_w = self.data.sensordata[start:end].reshape(-1, 3)
        self.hit_positions[:] = pos_w

        sensor_z = self.data.cam_xpos[self.camera_id, 2]
        height_scan = sensor_z - pos_w[:, 2] - config.HEIGHT_SCANNER_OFFSET
        height_scan = np.nan_to_num(
            height_scan,
            nan=config.HEIGHT_SCANNER_CLIP[1],
            posinf=config.HEIGHT_SCANNER_CLIP[1],
            neginf=config.HEIGHT_SCANNER_CLIP[0],
        )
        height_scan = np.clip(
            height_scan,
            config.HEIGHT_SCANNER_CLIP[0],
            config.HEIGHT_SCANNER_CLIP[1],
        ).astype(np.float32)

        if config.HEIGHT_SCANNER_FLIP_Y_FOR_ISAACLAB_ORDER:
            height_scan = height_scan.reshape(self.v_ray_num, self.h_ray_num)[::-1]
            height_scan = height_scan.reshape(-1)

        self.height_scan[:] = height_scan
        
        # flat_height = sensor_z - config.HEIGHT_SCANNER_OFFSET
        # self.height_scan[:] = flat_height
        
        return self.height_scan

    def draw_points(self, user_scn):
        if user_scn is None:
            return
        size = np.array([config.HEIGHT_SCANNER_POINT_RADIUS] * 3, dtype=np.float64)
        mat = np.eye(3, dtype=np.float64).reshape(-1)
        rgba = np.array(config.HEIGHT_SCANNER_POINT_RGBA, dtype=np.float32)

        for pos in self.hit_positions:
            if user_scn.ngeom >= user_scn.maxgeom:
                break
            if not np.all(np.isfinite(pos)):
                continue
            geom = user_scn.geoms[user_scn.ngeom]
            mujoco.mjv_initGeom(
                geom, mujoco.mjtGeom.mjGEOM_SPHERE, size, pos, mat, rgba
            )
            user_scn.ngeom += 1


class MujocoRaycasterEnv:
    def __init__(
        self,
        scene_path: str,
        plugin_library: str,
        sim_dt: float,
    ):
        mujoco.mj_loadPluginLibrary(plugin_library)
        self.model = mujoco.MjModel.from_xml_path(scene_path)
        self.data = mujoco.MjData(self.model)
        self.model.opt.timestep = sim_dt
        self.num_joints = self.model.nu
        self.viewer = None

        self.height_scanner = HeightScanner(
            self.model,
            self.data,
            config.HEIGHT_SCANNER_SENSOR_NAME,
            config.HEIGHT_SCANNER_CAMERA_NAME,
        )

    def sensor_address(self, sensor_name: str) -> int:
        sensor_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SENSOR, sensor_name
        )
        if sensor_id < 0:
            raise ValueError(f"Sensor '{sensor_name}' not found")
        return int(self.model.sensor_adr[sensor_id])

    def reset(self, default_joint_pos_sdk: np.ndarray, init_pos=None, init_quat_wxyz=None):
        self.data.qpos[:] = self.model.qpos0
        if init_pos is None:
            init_pos = config.INIT_BASE_POS
        if init_quat_wxyz is None:
            init_quat_wxyz = config.INIT_BASE_QUAT_WXYZ
        self.data.qpos[:3] = np.asarray(init_pos, dtype=np.float64)
        self.data.qpos[3:7] = np.asarray(init_quat_wxyz, dtype=np.float64)
        self.data.qpos[7 : 7 + self.num_joints] = default_joint_pos_sdk
        self.data.qvel[:] = 0.0
        self.data.ctrl[:] = 0.0
        # 射线插件每 n_step_update(=10) 次 sensor compute 才刷新一次,mj_forward 不推进
        # 仿真状态,这里连续 forward 足够次数,保证 reset 后第一次读到的扫描是有效数据
        # (否则首帧高度全 0,和训练分布不符)
        for _ in range(10):
            mujoco.mj_forward(self.model, self.data)
        self.height_scanner.update()

    def launch_viewer(self, key_callback=None):
        self.viewer = mujoco.viewer.launch_passive(
            self.model, self.data, key_callback=key_callback
        )
        self.viewer.cam.lookat[:] = np.asarray(config.VIEWER_LOOKAT, dtype=np.float64)
        self.viewer.cam.distance = config.VIEWER_DISTANCE
        self.viewer.cam.azimuth = config.VIEWER_AZIMUTH
        self.viewer.cam.elevation = config.VIEWER_ELEVATION

    def is_running(self) -> bool:
        return self.viewer is None or self.viewer.is_running()

    def step(self):
        mujoco.mj_step(self.model, self.data)

    def sync(self):
        if self.viewer is None:
            return
        # mujoco simulate 内置快捷键: 数字键 1-6 会切换 geom group 可见性,
        # 与出生点预设键冲突(按 2 会隐藏 group=2 的地形)。每帧强制恢复全部可见。
        self.viewer.opt.geomgroup[:] = 1
        self.viewer.sync()

    def draw_debug(self):
        if self.viewer is None:
            return
        self.viewer.user_scn.ngeom = 0
        if config.DRAW_HEIGHT_SCANNER_POINTS:
            self.height_scanner.draw_points(self.viewer.user_scn)
