"""
Offline inference for the SimLingo agent (no CARLA server required).

Feed a front-camera RGB image (plus optional ego state) and get back the
vehicle controls (steer, throttle, brake) and the planned trajectory
(predicted waypoints in the ego frame), exactly like the closed-loop CARLA
agent would compute them.

The input pipeline, prompt construction and control logic mirror
``team_code/agent_simlingo.py``. The CARLA-specific parts are replaced by
user-supplied values:

===========================   =====================================================
Closed loop (CARLA)           Offline
===========================   =====================================================
RGB from CARLA cameras        RGB image (numpy array, PIL image or file path)
GPS/IMU filtered with a UKF   position and heading are used directly (no filter)
speed from speedometer sensor speed in m/s is passed in
target point + navigation     route waypoints (world coords), an ego-frame
command from the leaderboard  target point, or a natural-language command
route plan
===========================   =====================================================

Example
-------
    from team_code.offline_agent import OfflineLingoAgent

    agent = OfflineLingoAgent("outputs/simlingo/checkpoints/epoch=013.ckpt/pytorch_model.pt")
    out = agent.predict(image_rgb, speed=8.4, command="follow the road")

    out["steer"], out["throttle"], out["brake"]  # controls
    out["pred_route"]                            # (F, 2) planned trajectory, ego frame, meters (x forward, y left)
    out["pred_route_world"]                      # (F, 2) in world coords, if position/heading given
    out["language"]                              # model's reasoning text (chain of thought)
"""

import importlib.util
import os
import sys
from collections import deque
from pathlib import Path

import cv2
import hydra
import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image
from scipy.interpolate import PchipInterpolator
from transformers import AutoConfig, AutoProcessor

from team_code.config_simlingo import GlobalConfig
from team_code.simlingo_utils import get_camera_extrinsics, get_camera_intrinsics
from simlingo_training.utils.custom_types import DrivingInput, LanguageLabel
from simlingo_training.utils.internvl2_utils import build_transform, dynamic_preprocess

# Configure pytorch for maximum performance (same as the closed-loop agent)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.allow_tf32 = True


# -----------------------------------------------------------------------------
# Small control helpers (adapted from team_code/transfuser_utils.py and
# team_code/nav_planner.py, MIT licence) so that this module stays free of any
# CARLA / leaderboard imports.
# -----------------------------------------------------------------------------

def normalize_angle(x):
    x = x % (2 * np.pi)  # force in range [0, 2 pi)
    if x > np.pi:  # move to [-pi, pi)
        x -= 2 * np.pi
    return x


def inverse_conversion_2d(point, translation, yaw):
    """Converts a world-frame 2D point into the ego frame (yaw in radians)."""
    rotation_matrix = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    return rotation_matrix.T @ (point - translation)


def conversion_2d(points, translation, yaw):
    """Converts ego-frame 2D points (N, 2) into world coordinates."""
    rotation_matrix = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    return (rotation_matrix @ np.asarray(points, dtype=float).T).T + np.asarray(translation, dtype=float)


class PIDController(object):
    """
    PID controller (same implementation as team_code/transfuser_utils.py)
    """

    def __init__(self, k_p=1.0, k_i=0.0, k_d=0.0, n=20):
        self.k_p = k_p
        self.k_i = k_i
        self.k_d = k_d

        self.window = deque([0 for _ in range(n)], maxlen=n)

    def step(self, error):
        self.window.append(error)

        if len(self.window) >= 2:
            integral = np.mean(self.window)
            derivative = self.window[-1] - self.window[-2]
        else:
            integral = 0.0
            derivative = 0.0

        return self.k_p * error + self.k_i * integral + self.k_d * derivative

    def reset(self):
        maxlen = self.window.maxlen or len(self.window)
        self.window = deque((0 for _ in range(maxlen)), maxlen=maxlen)


class LateralPIDController(object):
    """
    Lateral (steering) PID controller (same implementation as
    team_code/nav_planner.py)
    """

    def __init__(self, k_p=3.118357247806046, k_d=1.3782508892109167, k_i=0.6406067986034124, speed_scale=0.9755321901954155, speed_offset=1.9152884533402488, default_lookahead=24, speed_threshold=23.150102938235136, n=6, inference_mode=False):
        self.k_p = k_p
        self.k_d = k_d
        self.k_i = k_i
        self.speed_scale = speed_scale
        self.speed_offset = speed_offset
        self.default_lookahead = default_lookahead
        self.speed_threshold = speed_threshold
        self.n = n
        self.inference_mode = inference_mode  # False when used with a trained model, as in LingoAgent

        self._window = []

    def step(self, route_np, current_speed):
        current_speed = current_speed * 3.6
        if self.inference_mode:
            n_lookahead = np.clip(self.speed_scale * current_speed + self.speed_offset, 24, 105) / 10  # range [2.4, 10.5]
            n_lookahead = n_lookahead - 2
            n_lookahead = int(min(n_lookahead, route_np.shape[0] - 1))  # range [2, 9]
        else:
            n_lookahead = int(min(np.clip(self.speed_scale * current_speed + self.speed_offset, 24, 105), route_np.shape[0] - 1))

        n_lookahead = min(n_lookahead, len(route_np) - 1)
        desired_heading_vec = route_np[n_lookahead]

        yaw_path = np.arctan2(desired_heading_vec[1], desired_heading_vec[0])
        heading_error = (yaw_path) % (2 * np.pi)
        heading_error = heading_error if heading_error < np.pi else heading_error - 2 * np.pi

        # the scaling is a leftover from a previous less efficient implementation,
        # on which the parameters were optimized
        heading_error = heading_error * 180. / np.pi / 90.

        self._window.append(heading_error)
        self._window = self._window[-self.n:]

        derivative = 0. if len(self._window) == 1 else self._window[-1] - self._window[-2]
        integral = np.mean(self._window)

        steering = np.clip(self.k_p * heading_error + self.k_d * derivative + self.k_i * integral, -1., 1.).item()

        return steering

    def reset(self):
        self._window = []


class OfflineRoutePlanner(object):
    """
    Simplified copy of team_code/nav_planner.RoutePlanner: instead of a
    leaderboard global plan it consumes a plain list of world waypoints.

    Supported entry formats:
      - (x, y)                        command defaults to keep straight (4)
      - (x, y, command)               command is a RoadOption value in 1..6
      - (position_array, command)     leaderboard style, e.g. (np.array([x, y, z]), 3)
    """

    KEEP_STRAIGHT = 4  # RoadOption value for "keep straight / follow the road"

    def __init__(self, min_distance=7.5, max_distance=50.0):
        self.min_distance = min_distance
        self.max_distance = max_distance
        self.route = deque()          # deque of (pos np.array, cmd int)
        self.route_distances = deque()

    @staticmethod
    def _parse_entry(entry):
        if isinstance(entry, (tuple, list)) and len(entry) == 2 and isinstance(entry[0], (tuple, list, np.ndarray)):
            pos = np.asarray(entry[0], dtype=float).ravel()
            cmd = int(entry[1])
        else:
            arr = np.asarray(entry, dtype=float).ravel()
            if len(arr) == 2:
                pos, cmd = arr, OfflineRoutePlanner.KEEP_STRAIGHT
            elif len(arr) == 3:
                pos, cmd = arr[:2], int(arr[2])
            else:
                raise ValueError(f"Route entry {entry} is not (x, y), (x, y, cmd) or (pos, cmd)")
        if len(pos) < 2:
            raise ValueError(f"Route entry {entry} has fewer than 2 coordinates")
        return pos[:2], cmd

    def set_route(self, route_entries):
        self.route.clear()
        for entry in route_entries:
            self.route.append(self._parse_entry(entry))

        self.route_distances.append(0.0)
        for i in range(1, len(self.route)):
            diff = self.route[i][0] - self.route[i - 1][0]
            self.route_distances.append(float(np.hypot(diff[0], diff[1])))

    def run_step(self, position):
        """
        Returns the remaining route (deque of (pos, cmd)) starting from the
        point just beyond the target (farthest point within min_distance of
        the ego). Handles routes where the ego is not at the start (e.g. a
        full loop route from records.json.gz).
        """
        position = np.asarray(position, dtype=float).ravel()[:2]
        n = len(self.route)
        if n <= 2:
            return self.route

        # Find the ego's nearest route index
        ego_idx = 0
        best_d = float("inf")
        for i in range(n):
            d = float(np.hypot(self.route[i][0][0] - position[0],
                               self.route[i][0][1] - position[1]))
            if d < best_d:
                best_d = d
                ego_idx = i

        # Walk forward from ego_idx, find the farthest point within min_distance
        to_pop = ego_idx
        farthest_in_range = -np.inf
        cumulative_distance = 0.0
        for offset in range(1, n):
            i = (ego_idx + offset) % n
            if cumulative_distance > self.max_distance:
                break
            # Arc distance from previous point
            prev_i = (ego_idx + offset - 1) % n
            if offset == 1:
                # First segment: from ego position to first route point ahead
                cumulative_distance = float(np.hypot(
                    self.route[i][0][0] - position[0],
                    self.route[i][0][1] - position[1]))
            else:
                cumulative_distance += float(np.hypot(
                    self.route[i][0][0] - self.route[prev_i][0][0],
                    self.route[i][0][1] - self.route[prev_i][0][1]))

            euclid = float(np.hypot(
                self.route[i][0][0] - position[0],
                self.route[i][0][1] - position[1]))

            if farthest_in_range < euclid <= self.min_distance:
                farthest_in_range = euclid
                to_pop = i

        # Pop all points up to and including the target
        for _ in range(to_pop):
            if len(self.route) > 2:
                self.route.popleft()
                self.route_distances.popleft()

        return self.route


# -----------------------------------------------------------------------------
# Offline agent
# -----------------------------------------------------------------------------

# Default target point (ego frame, meters) used when no route / target point is
# given. The CARLA route planner (min distance 7.5 m, dense 1 m route spacing)
# targets the farthest point within 7.5 m of the ego, i.e. ~8 m ahead, so we
# approximate that.
DEFAULT_TARGET_POINT = np.array([8.0, 0.0])

# Same command mapping as LingoAgent.tick (RoadOption -> language)
COMMAND_MAP = {
    1: 'go left at the next intersection',
    2: 'go right at the next intersection',
    3: 'go straight at the next intersection',
    4: 'follow the road',
    5: 'do a lane change to the left',
    6: 'do a lane change to the right',
}


class OfflineLingoAgent:
    """
    SimLingo agent for offline inference.

    Parameters
    ----------
    checkpoint_path:
        Path to the model weights, either a weights file (e.g.
        ``outputs/<run>/checkpoints/epoch=013.ckpt/pytorch_model.pt``), a
        PyTorch-Lightning ``.ckpt`` file, or a DeepSpeed checkpoint directory.
        The training config is read from the ``.hydra/config.yaml`` that sits
        next to the checkpoint (parent directories are searched).
    device:
        'cuda' / 'cpu'. Defaults to CUDA if available.
    eval_route_as:
        'target_point' (default) or 'command'. Controls how the navigation
        context is fed to the model:
          - target_point: an ego-frame target waypoint (from ``route`` or
            ``target_point``) is encoded as the ``<TARGET_POINT>`` token.
          - command:      a natural-language command string is used.
    use_cot:
        If True the prompt asks for a chain-of-thought ("What should the ego
        do next?"), matching the default of the closed-loop agent.
    pretrained_cache_dir:
        Root for the InternVL2 cache (default ``pretrained``). Must contain
        (or be able to download) the HF repo of the vision model, including
        its ``conversation.py``.
    model_eval:
        If True, the model is put in eval mode after loading. Default is
        False to match the closed-loop evaluation, which never calls
        ``model.eval()``.
    """

    def __init__(self,
                 checkpoint_path,
                 device=None,
                 eval_route_as=None,
                 use_cot=None,
                 pretrained_cache_dir="pretrained",
                 model_eval=False):
        self.checkpoint_path = str(checkpoint_path)
        self.device = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.pretrained_cache_dir = pretrained_cache_dir

        # Same runtime config as the closed-loop agent
        self.config = GlobalConfig()
        if eval_route_as is not None:
            self.config.eval_route_as = eval_route_as
        if use_cot is not None:
            self.config.use_cot = use_cot

        self.step = 0
        self.T = 1
        self.image_buffer = deque(maxlen=5)  # same as the agent (fps=5, history=1)
        self.route_planner = OfflineRoutePlanner(
            min_distance=7.5, max_distance=50.0)  # same range as LingoAgent
        self.last_command = -1
        self.last_command_tmp = -1
        self.target_point_prev = [1e5, 1e5, 1e5]

        # Controllers (same gains as LingoAgent.setup)
        self.speed_controller = PIDController(k_p=self.config.speed_kp,
                                              k_i=self.config.speed_ki,
                                              k_d=self.config.speed_kd,
                                              n=self.config.speed_n)
        self.turn_controller = LateralPIDController(inference_mode=False)

        # ---- Load training config from the checkpoint ----
        self.cfg = self._load_hydra_config()
        self.cfg.model.vision_model.use_global_img = self.cfg.data_module.use_global_img

        # If the config defers to the model, resolve it from the dataset config
        if self.config.eval_route_as in (-1, None):
            route_as = getattr(self.cfg.data_module.base_dataset, 'route_as', 'target_point')
            self.config.eval_route_as = route_as.replace('_command', '')

        # ---- Processor / tokenizer (same special tokens as LingoAgent.setup) ----
        self.processor = AutoProcessor.from_pretrained(self.cfg.model.vision_model.variant, trust_remote_code=True)
        if 'tokenizer' in self.processor.__dict__:
            self.tokenizer = self.processor.tokenizer
        else:
            self.tokenizer = self.processor
        self.tokenizer.add_special_tokens({
            'additional_special_tokens': ['<WAYPOINTS>', '<WAYPOINTS_DIFF>', '<ORG_WAYPOINTS_DIFF>',
                                          '<ORG_WAYPOINTS>', '<WAYPOINT_LAST>', '<ROUTE>', '<ROUTE_DIFF>',
                                          '<TARGET_POINT>']})
        self.tokenizer.padding_side = "left"

        # ---- Model ----
        cache_dir = os.path.join(self.pretrained_cache_dir, self.cfg.model.vision_model.variant.split('/')[1])
        default_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        self.model = hydra.utils.instantiate(
            self.cfg.model,
            cfg_data_module=self.cfg.data_module,
            processor=self.processor,
            cache_dir=cache_dir,
            _recursive_=False,
        ).to(self.device)
        torch.set_default_dtype(default_dtype)
        self.model.load_state_dict(self._load_state_dict(self.checkpoint_path))
        # The closed-loop agent (agent_simlingo.py) never calls model.eval(), so
        # open-loop inference keeps the model in train mode by default for parity.
        # Set model_eval=True to opt into eval mode.
        if model_eval:
            self.model.eval()

        # Number of image tokens per patch (same computation as LingoAgent)
        tmp_config = AutoConfig.from_pretrained(self.cfg.model.vision_model.variant, trust_remote_code=True)
        image_size = tmp_config.force_image_size or tmp_config.vision_config.image_size
        patch_size = tmp_config.vision_config.patch_size
        self.num_image_token = int((image_size // patch_size) ** 2 * (tmp_config.downsample_ratio ** 2))

    # ------------------------------------------------------------------ #
    # Setup helpers
    # ------------------------------------------------------------------ #

    def _load_hydra_config(self):
        p = Path(self.checkpoint_path)
        for parent in (p.parent, p.parent.parent, p.parent.parent.parent):
            candidate = parent / '.hydra' / 'config.yaml'
            if candidate.exists():
                return OmegaConf.load(candidate)
        raise FileNotFoundError(
            f"Could not find a training config (.hydra/config.yaml) next to checkpoint "
            f"{self.checkpoint_path}. Looked in: {[str(p.parent), str(p.parent.parent), str(p.parent.parent.parent)]}. "
            f"Make sure the checkpoint was saved by this repo's training code.")

    @staticmethod
    def _load_state_dict(checkpoint_path):
        if os.path.isdir(checkpoint_path):
            # DeepSpeed zero checkpoint directory
            from deepspeed.utils.zero_to_fp32 import get_fp32_state_dict_from_zero_checkpoint
            return get_fp32_state_dict_from_zero_checkpoint(checkpoint_path)

        state_dict = torch.load(checkpoint_path, map_location="cpu")
        if not isinstance(state_dict, dict):
            raise ValueError(f"Could not interpret the checkpoint at {checkpoint_path}")

        # PyTorch-Lightning checkpoint
        if 'state_dict' in state_dict and isinstance(state_dict['state_dict'], dict):
            state_dict = state_dict['state_dict']

        # Strip DDP "module." prefix if present
        if any(k.startswith('module.') for k in state_dict):
            state_dict = {k[len('module.'):] if k.startswith('module.') else k: v for k, v in state_dict.items()}
        return state_dict

    def _get_conv_module(self):
        """Loads (and caches) the InternLM chat template, same as LingoAgent.tick."""
        if getattr(self, '_conv_module', None) is not None:
            return self._conv_module

        cache_dir = os.path.abspath(os.path.join(self.pretrained_cache_dir,
                                                 self.cfg.model.vision_model.variant.split('/')[1]))
        model_path = os.path.join(cache_dir, 'conversation.py')
        if not os.path.exists(model_path):
            from huggingface_hub import snapshot_download
            snapshot_download(repo_id=self.cfg.model.vision_model.variant, local_dir=cache_dir)

        spec = importlib.util.spec_from_file_location('get_conv_template', model_path)
        conv_module = importlib.util.module_from_spec(spec)
        sys.modules['get_conv_template'] = conv_module
        spec.loader.exec_module(conv_module)

        self._conv_module = conv_module
        return conv_module

    # ------------------------------------------------------------------ #
    # Preprocessing (mirrors LingoAgent.tick)
    # ------------------------------------------------------------------ #

    @staticmethod
    def _to_uint8_rgb(image, bgr):
        """Accepts numpy arrays (H, W, 3), PIL images or file paths; returns uint8 RGB."""
        if isinstance(image, str):
            image = np.asarray(Image.open(image).convert('RGB'))
            bgr = False
        elif isinstance(image, Image.Image):
            image = np.asarray(image.convert('RGB'))
            bgr = False
        image = np.asarray(image)
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"Expected an RGB image (H, W, 3), got shape {image.shape}")
        image = np.ascontiguousarray(image)
        if image.dtype != np.uint8:
            if image.max() <= 1.0:
                image = (image * 255.0).round()
            image = np.clip(image, 0, 255).astype(np.uint8)
        if bgr:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return image

    def _preprocess_image(self, image, bgr=False):
        """
        JPEG round-trip + bottom crop + InternVL2 dynamic patching, exactly as
        in LingoAgent.tick. Returns (rgb [1, C, H, W], processed_image
        [1, T, N, C, h, w], num_patches).
        """
        camera = self._to_uint8_rgb(image, bgr=bgr)

        # Also add jpg artifacts at test time, because the training data was saved as jpg.
        bgr_img = cv2.cvtColor(camera, cv2.COLOR_RGB2BGR)
        _, compressed_image_i = cv2.imencode('.jpg', bgr_img)
        camera = cv2.imdecode(compressed_image_i, cv2.IMREAD_UNCHANGED)

        rgb_pos = cv2.cvtColor(camera, cv2.COLOR_BGR2RGB)
        # Crop the bottom, same as during training (cut_bottom_quarter)
        rgb_pos = rgb_pos[:int(rgb_pos.shape[0] - (rgb_pos.shape[0] * 4.8) // 16), :, :]

        # Switch to pytorch channel first order
        rgb_pos = np.transpose(rgb_pos, (2, 0, 1))
        rgb = np.array([rgb_pos])
        self.image_buffer.append(rgb)

        # InternVL2 dynamic preprocessing (same as LingoAgent.tick)
        T, C, H, W = rgb.shape
        assert T == 1 and C == 3
        transform = build_transform(input_size=448)
        image_pil = Image.fromarray(rgb.squeeze(0).transpose(1, 2, 0))
        images = dynamic_preprocess(image_pil, image_size=448,
                                    use_thumbnail=self.cfg.model.vision_model.use_global_img, max_num=2)
        pixel_values = torch.stack([transform(image) for image in images])
        num_patches = pixel_values.shape[0]
        processed_image = pixel_values.view(1, self.T, num_patches, C,
                                            pixel_values.shape[2], pixel_values.shape[3])
        return rgb, processed_image, num_patches

    # ------------------------------------------------------------------ #
    # Prompt construction (mirrors LingoAgent.tick)
    # ------------------------------------------------------------------ #

    def _build_prompt(self, prompt_text, prompt_batch_list, num_patches):
        conv_module = self._get_conv_module()
        template = conv_module.get_conv_template('internlm2-chat')

        content = prompt_text
        if '<image>' not in content:
            content = '<image>\n' + content
        template.append_message(template.roles[0], content)
        template.append_message(template.roles[1], None)

        query = template.get_prompt()
        # remove system prompt
        system_prompt = template.system_template.replace('{system_message}', template.system_message) + template.sep
        query = query.replace(system_prompt, '')

        IMG_START_TOKEN = '<img>'
        IMG_END_TOKEN = '</img>'
        IMG_CONTEXT_TOKEN = '<IMG_CONTEXT>'
        # number of patches produced by dynamic_preprocess (2 for the standard
        # ~2:1 aspect ratio, i.e. the same value the agent hardcodes)
        image_tokens = IMG_START_TOKEN + IMG_CONTEXT_TOKEN * self.num_image_token * num_patches + IMG_END_TOKEN
        query = query.replace('<image>', image_tokens, 1)

        prompt_batch_list.append(query)

    # ------------------------------------------------------------------ #
    # Inference (mirrors LingoAgent.tick + run_step + control_pid)
    # ------------------------------------------------------------------ #

    @torch.inference_mode()
    def predict(self,
                image,
                speed=0.0,
                position=None,
                heading=0.0,
                route=None,
                command=None,
                target_point=None,
                custom_prompt=None,
                bgr=False):
        """
        Runs one inference step on a single image.

        Parameters
        ----------
        image : np.ndarray / PIL.Image / str
            Front camera image, RGB (H, W, 3). If ``bgr=True`` the array is
            interpreted as BGR (e.g. read with cv2).
        speed : float
            Ego speed in m/s.
        position : (x, y) or None
            Ego position in world (CARLA) coordinates. Required to derive the
            target point from ``route``.
        heading : float
            Ego heading/yaw in radians (CARLA convention, 0 = +x axis).
        route : list or None
            World waypoints, each ``[x, y]`` or ``[x, y, command]`` (command is
            a RoadOption value 1..6, 4 = keep straight).
        command : str or None
            Natural-language navigation command (used in command mode), e.g.
            "go left at the next intersection in 30 meters".
        target_point : (x, y) or None
            Ego-frame target waypoint in meters (x forward, y left). If given,
            it is used directly and ``route`` is ignored for the target point.
        custom_prompt : str or None
            Free-text instruction appended to the prompt (instruction
            following), mirroring ``LingoAgent.custom_prompt``.
        bgr : bool
            Set True if the image array is BGR instead of RGB.

        Returns
        -------
        dict with:
            steer, throttle, brake      controls
            pred_route                  (F, 2) planned trajectory, ego frame, meters
            pred_route_world            (F, 2) in world coords (needs position)
            pred_speed_wps              (F, 2) speed waypoints, ego frame, meters
            target_point                (2,) ego-frame target point used
            command                     command value/string used for the prompt
            language                    model's reasoning text
            prompt                      full prompt text
            speed, position, heading    echo of the inputs
        """
        self.step += 1

        mode = self.config.eval_route_as
        if mode not in ('target_point', 'target_point_command', 'command'):
            raise ValueError(f"Unsupported eval_route_as={mode!r}, expected 'target_point' or 'command'")

        # ---- Image ----
        rgb, processed_image, num_patches = self._preprocess_image(image, bgr=bgr)

        heading = normalize_angle(float(heading))
        position = np.asarray(position, dtype=float).ravel() if position is not None else None
        if position is not None and position.shape[0] < 2:
            raise ValueError(f"position must have at least (x, y), got {position}")

        # ---- Target point / command ----
        placeholder_batch_list = []
        route_command = 4

        if target_point is not None:
            ego_target_point = np.asarray(target_point, dtype=float).ravel()[:2]
            ego_next_target_point = ego_target_point
        elif route is not None:
            if position is None:
                raise ValueError("A route was provided, so an ego position (x, y) in world "
                                 "coordinates is required to compute the target point.")
            self.route_planner.set_route(route)
            waypoint_route = self.route_planner.run_step(position)

            if len(waypoint_route) > 2:
                target_wp, far_command = waypoint_route[1]
                next_target_wp, next_far_command = waypoint_route[2]
            elif len(waypoint_route) > 1:
                target_wp, far_command = waypoint_route[1]
                next_target_wp, next_far_command = waypoint_route[1]
            else:
                target_wp, far_command = waypoint_route[0]
                next_target_wp, next_far_command = waypoint_route[0]

            route_command = int(getattr(far_command, 'value', far_command))
            ego_target_point = inverse_conversion_2d(target_wp[:2], position[:2], heading)
            ego_next_target_point = inverse_conversion_2d(next_target_wp[:2], position[:2], heading)
        else:
            ego_target_point = DEFAULT_TARGET_POINT.copy()
            ego_next_target_point = DEFAULT_TARGET_POINT + np.array([1.0, 0.0])

        # Command history state (used for the command-mode prompt, same as the agent)
        if self.last_command_tmp != route_command:
            self.last_command = self.last_command_tmp
        self.last_command_tmp = route_command

        speed = round(float(speed), 1)

        # ---- Prompt ----
        if mode in ('target_point', 'target_point_command'):
            target_points = [ego_target_point, ego_next_target_point]
            target_points_np = np.array(target_points)
            tmp = {self.tokenizer.convert_tokens_to_ids('<TARGET_POINT>'): target_points_np}
            placeholder_batch_list.append(tmp)
            prompt_tp = "Target waypoint: <TARGET_POINT><TARGET_POINT>."
            used_command = route_command
        else:  # command mode
            if command is not None:
                prompt_tp = f'Command: {command}.'
                used_command = command
            else:
                dist_to_command = int(np.linalg.norm(ego_target_point))
                command_str = COMMAND_MAP.get(route_command, COMMAND_MAP[4])
                next_command_str = command_str
                if self.last_command in [1, 2, 3] and route_command == 4:
                    next_command_str = command_str
                    command_str = COMMAND_MAP.get(self.last_command, COMMAND_MAP[4])

                if command_str != next_command_str:
                    next_command_str = f' then {next_command_str}'
                else:
                    next_command_str = ''

                if route_command == 4:
                    prompt_tp = f'Command: {command_str}{next_command_str}.'
                else:
                    prompt_tp = f'Command: {command_str} in {dist_to_command} meter{next_command_str}.'
                used_command = route_command

        if self.config.use_cot:
            prompt = f"Current speed: {speed} m/s. {prompt_tp} What should the ego do next?"
        else:
            prompt = f"Current speed: {speed} m/s. {prompt_tp} Predict the waypoints."

        if custom_prompt is not None:
            prompt = f"Current speed: {speed} m/s. {prompt_tp} {custom_prompt}"

        self.prompt = prompt
        self.prompt_tp = prompt_tp

        # ---- Conversation template + tokenization (same as LingoAgent.tick) ----
        prompt_batch_list = []
        self._build_prompt(prompt, prompt_batch_list, num_patches)

        prompt_tokenized = self.tokenizer(prompt_batch_list, padding=True, return_tensors="pt",
                                          return_offsets_mapping=True, add_special_tokens=False)
        prompt_tokenized_ids = prompt_tokenized["input_ids"]
        prompt_tokenized_valid = prompt_tokenized["input_ids"] != self.tokenizer.pad_token_id
        prompt_tokenized_mask = prompt_tokenized_valid

        ll = LanguageLabel(
            phrase_ids=prompt_tokenized_ids.to(self.device),
            phrase_valid=prompt_tokenized_valid.to(self.device),
            phrase_mask=prompt_tokenized_mask.to(self.device),
            placeholder_values=placeholder_batch_list,
            language_string=prompt_batch_list,
            loss_masking=None,
        )

        # ---- DrivingInput (same as LingoAgent.tick) ----
        B, T, num_patches, C, H, W = processed_image.shape
        assert B == 1 and T == self.T and C == 3

        driving_input = DrivingInput(
            camera_images=processed_image.to(self.device).bfloat16(),
            image_sizes=None,
            camera_intrinsics=torch.repeat_interleave(get_camera_intrinsics(W, H, 110).unsqueeze(0), 1, dim=0)
            .view(1, 3, 3).float().to(self.device),
            camera_extrinsics=torch.repeat_interleave(get_camera_extrinsics().unsqueeze(0), 1, dim=0)
            .view(1, 4, 4).float().to(self.device),
            vehicle_speed=torch.FloatTensor([speed]).unsqueeze(0).to(self.device, dtype=torch.float32),
            target_point=torch.from_numpy(ego_target_point[np.newaxis]).to(self.device, dtype=torch.float32),
            prompt=ll,
            prompt_inference=ll,
        )

        # ---- Model forward (same as LingoAgent.run_step) ----
        pred_speed_wps, pred_route, language = self.model(driving_input)
        pred_speed_wps = pred_speed_wps.float() if pred_speed_wps is not None else None
        pred_route = pred_route.float() if pred_route is not None else None
        if pred_route is None:
            raise RuntimeError("The model did not return a predicted trajectory. "
                               "Check that the checkpoint matches this model config.")

        # ---- Control (same as LingoAgent.control_pid) ----
        steer, throttle, brake = self._control_pid(pred_route, torch.FloatTensor([speed]), pred_speed_wps)

        result = {
            "steer": float(steer),
            "throttle": float(throttle),
            "brake": float(brake),
            "pred_route": pred_route[0].cpu().numpy(),  # (F, 2) ego frame, meters
            "pred_speed_wps": pred_speed_wps[0].cpu().numpy() if pred_speed_wps is not None else None,
            "target_point": ego_target_point,
            "command": used_command,
            "language": language[0] if language else "",
            "prompt": self.prompt,
            "speed": speed,
            "position": position,
            "heading": heading,
        }
        if position is not None:
            result["pred_route_world"] = conversion_2d(result["pred_route"], position[:2], heading)
            if result["pred_speed_wps"] is not None:
                result["pred_speed_wps_world"] = conversion_2d(result["pred_speed_wps"], position[:2], heading)
        return result

    # ------------------------------------------------------------------ #
    # Control (same as LingoAgent.control_pid + interpolate_waypoints)
    # ------------------------------------------------------------------ #

    def _control_pid(self, route_waypoints, velocity, speed_waypoints):
        """
        Predicts vehicle control from the predicted route and speed waypoints
        (identical to LingoAgent.control_pid).
        """
        assert route_waypoints.size(0) == 1
        route_waypoints = route_waypoints[0].data.cpu().numpy()
        speed = velocity[0].data.cpu().numpy()
        speed_waypoints = speed_waypoints[0].data.cpu().numpy()

        # m / s required to drive
        one_second = int(self.config.carla_fps // (self.config.wp_dilation * self.config.data_save_freq))
        half_second = one_second // 2
        desired_speed = np.linalg.norm(speed_waypoints[half_second - 2] - speed_waypoints[one_second - 2]) * 2.0

        brake = ((desired_speed < self.config.brake_speed) or ((speed / desired_speed) > self.config.brake_ratio))

        delta = np.clip(desired_speed - speed, 0.0, self.config.clip_delta)
        throttle = self.speed_controller.step(delta)
        throttle = np.clip(throttle, 0.0, self.config.clip_throttle)
        throttle = throttle if not brake else 0.0

        route_interp = self._interpolate_waypoints(route_waypoints.squeeze())

        steer = self.turn_controller.step(route_interp, speed)

        steer = np.clip(steer, -1.0, 1.0)
        steer = round(steer, 3)

        return steer, throttle, brake

    def _interpolate_waypoints(self, waypoints):
        """In: Waypoints NxD. Out: waypoints equally spaced 0.1 m across D (same as LingoAgent)."""
        waypoints = waypoints.copy()
        waypoints = np.concatenate((np.zeros_like(waypoints[:1]), waypoints))
        shift = np.roll(waypoints, 1, axis=0)
        shift[0] = shift[1]

        dists = np.linalg.norm(waypoints - shift, axis=1)
        dists = np.cumsum(dists)
        dists += np.arange(0, len(dists)) * 1e-4  # Prevents dists not being strictly increasing

        interp = PchipInterpolator(dists, waypoints, axis=0)

        x = np.arange(0.1, dists[-1], 0.1)

        interp_points = interp(x)

        # There is a possibility that all points are at 0, meaning there is no
        # point distanced 0.1. In this case we output the last waypoint.
        if interp_points.shape[0] == 0:
            interp_points = waypoints[None, -1]

        return interp_points

    # ------------------------------------------------------------------ #

    def reset(self):
        """Resets the per-sequence state (PID buffers, command history). Call between sequences."""
        self.step = 0
        self.speed_controller.reset()
        self.turn_controller.reset()
        self.last_command = -1
        self.last_command_tmp = -1
        self.target_point_prev = [1e5, 1e5, 1e5]
        self.image_buffer.clear()
        self.route_planner = OfflineRoutePlanner(min_distance=self.route_planner.min_distance,
                                                 max_distance=self.route_planner.max_distance)

    def reset_controls(self):
        """
        Resets only the PID controller state (speed + lateral steering).

        In open-loop evaluation the control computed for a frame is never
        executed in a simulator, so there is no feedback between consecutive
        frames. Resetting the PID buffers before each frame makes every
        frame's control a function of that frame alone (fresh integral/
        derivative state), which is the desired semantics when comparing
        sequences of footage. Call between sequences for a full reset.
        """
        self.speed_controller.reset()
        self.turn_controller.reset()
