# mirte_wrist_depth

Metric depth from the MIRTE Master's gripper (wrist) camera. The camera is RGB only; this ROS 2 package estimates a depth map in metres from each frame with a monocular depth model, so the robot can tell how far away an object is before it grasps.

It is used by the [T-FunS3D demo](https://github.com/p4mars/T-FunS3D_Demo): `mirte_demo.launch.py` starts it by default, and the MIRTE grasp drives to the object's measured distance. It has no dependency on that repository and runs on its own.

Three depth models (backends):

| Backend | Model | Runtime | Needs the focal length |
|---|---|---|---|
| `wristdepth` (default) | [WristDepth](https://huggingface.co/christianengel/WristDepth), a Depth Pro 2 fine-tune for wrist cameras | ONNX Runtime (CUDA) | yes |
| `depth_anything` | [Depth Anything V2 Metric Indoor Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf) | transformers / PyTorch | no |
| `yolo26` | Ultralytics YOLO26 depth (`yolo26s-depth.pt`) | ultralytics / PyTorch | no |

WristDepth takes about 0.13 s per frame on the Jetson Orin (CUDA).

---

## Requirements

- ROS 2 Humble with `cv_bridge`, `depth_image_proc` and `rclcpp_components` (the pointcloud option).
- Python: NumPy, OpenCV, and per backend `onnxruntime-gpu` (wristdepth), `torch` + `transformers` (depth_anything, `object_distance`), `ultralytics` (yolo26).
- The MIRTE gripper camera driver publishing `/gripper_camera/image_raw/compressed` and, ideally, `/gripper_camera/camera_info`.

On the T-FunS3D Jetson everything except `onnxruntime-gpu` and `ultralytics` is already in the `t-funs3d` Docker image.

## Install

Clone into the `src` folder of a colcon workspace:

```bash
cd ~/demo_ws/src
git clone git@github.com:AntreasK24/mirte-depth.git mirte_wrist_depth
```

### Python packages (T-FunS3D container)

The `t-funs3d` image sets `PYTHONNOUSERSITE=1`, so `pip install --user` is not seen. Install the extra packages into `~/demo_ws/pylibs` instead. The launch file adds that folder to the node's `PYTHONPATH` itself (and `docker/run.sh` does so for every shell). Use `--no-deps`, so pip leaves the image's torch and numpy alone:

```bash
# wristdepth: ONNX Runtime with CUDA (Jetson build, JetPack 6 / CUDA 12.6)
pip3 install --no-deps --target ~/demo_ws/pylibs flatbuffers \
    'onnxruntime-gpu==1.24.0' --extra-index-url https://pypi.jetson-ai-lab.io/jp6/cu126/+simple

# yolo26 only
pip3 install --no-deps --target ~/demo_ws/pylibs ultralytics==8.4.233 ultralytics-thop
```

Elsewhere, a normal `pip install onnxruntime-gpu` (or `ultralytics`) works.

### Weights

```bash
# wristdepth
mkdir -p ~/models/wristdepth/onnx
wget -O ~/models/wristdepth/onnx/model_fp16.onnx \
    https://huggingface.co/christianengel/WristDepth/resolve/main/onnx/model_fp16.onnx

# yolo26 (an Ultralytics release asset)
mkdir -p ~/models/yolo26 && cd ~/models/yolo26
python3 -c "from ultralytics.utils.downloads import attempt_download_asset as d; d('yolo26s-depth.pt')"

# depth_anything, and the OWL-ViT detector for object_distance (HuggingFace cache)
HF_HUB_OFFLINE=0 huggingface-cli download depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf
HF_HUB_OFFLINE=0 huggingface-cli download google/owlvit-base-patch32
```

If the WristDepth file is missing, the node tries to download it from HuggingFace (`hf_repo`), which fails when the hub is offline (as in the T-FunS3D container), so download it first.

### Build

```bash
cd ~/demo_ws
colcon build --symlink-install --packages-select mirte_wrist_depth
source install/setup.bash
```

### Camera intrinsics

The gripper camera's intrinsics are set in one place, `config/params.yaml`: `fx_px`, `fy_px`, `cx_px`, `cy_px` from the calibration's camera matrix (`~/demo_ws/gripper_cam_calibration/ost.yaml`), at the calibration's image width `calib_width`. The depth node scales them to the image size it receives, uses `fx` for WristDepth, and publishes them on `/wrist_depth/camera_info`, which `click_depth` and `object_distance` read. After a recalibration, update only these five values.

With `fx_px: 0.0` the node takes the intrinsics from `/gripper_camera/camera_info` instead. With neither, wristdepth publishes nothing and warns `no fx`.

---

## Usage

### Depth node

```bash
ros2 launch mirte_wrist_depth wrist_depth.launch.py                    # wristdepth
ros2 launch mirte_wrist_depth wrist_depth.launch.py backend:=yolo26
ros2 launch mirte_wrist_depth wrist_depth.launch.py pointcloud:=true   # also /wrist_depth/points
```

| Launch argument | Default | Meaning |
|---|---|---|
| `backend` | `wristdepth` | `wristdepth`, `depth_anything` or `yolo26` |
| `pointcloud` | `false` | also publish a point cloud with `depth_image_proc` |

| Topic | Type | |
|---|---|---|
| `/gripper_camera/image_raw/compressed` (in) | `sensor_msgs/CompressedImage` | camera frames (a topic not ending in `/compressed` is read as a raw `Image`) |
| `/gripper_camera/camera_info` (in) | `sensor_msgs/CameraInfo` | optional; focal length and the published camera_info |
| `/wrist_depth/depth` (out) | `sensor_msgs/Image`, `32FC1` | depth in metres, same size and stamp as the input frame; NaN where invalid |
| `/wrist_depth/camera_info` (out) | `sensor_msgs/CameraInfo` | the intrinsics (config, else input camera_info) at the depth image size |
| `/wrist_depth/points` (out) | `sensor_msgs/PointCloud2` | with `pointcloud:=true` |

The node always works on the newest frame and drops the ones that arrived during inference, so the depth rate is the model's speed, not the camera's. The output's `frame_id` is `frame_id` from the config (`gripper_camera_link`), because the camera driver stamps `default_cam`.

Parameters (`config/params.yaml`):

| Parameter | Default | Meaning |
|---|---|---|
| `image_topic` | `/gripper_camera/image_raw/compressed` | input frames |
| `camera_info_topic` | `/gripper_camera/camera_info` | input camera_info |
| `frame_id` | `gripper_camera_link` | frame of the published depth |
| `fx_px`, `fy_px`, `cx_px`, `cy_px` | 764.6, 759.4, 291.3, 209.8 | intrinsics in pixels at `calib_width`; `fx_px: 0` = from camera_info |
| `calib_width` | 640 | image width the intrinsics were calibrated at |
| `model_path` | `~/models/wristdepth/onnx/model_fp16.onnx` | WristDepth ONNX model |
| `providers` | `[CUDAExecutionProvider, CPUExecutionProvider]` | ONNX Runtime providers, first available wins |
| `da_model_id` | `depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf` | Depth Anything model |
| `da_input_hw` | `[364, 476]` | Depth Anything input size (multiples of 14) |
| `yolo_model` | `~/models/yolo26/yolo26s-depth.pt` | YOLO26 depth weights |
| `yolo_imgsz` / `yolo_device` / `yolo_half` | 768 / `"0"` / true | YOLO26 input size, GPU and FP16 |

### Click to measure

With the depth node running, open a window showing the camera image and the depth map (colour, 5 cm to 2 m, near = warm); click a pixel to get its depth `Z` and its straight-line range in cm (median over a `patch` × `patch` window, default 5 px), shown in the window and the log. `q` or Esc quits.

```bash
ros2 run mirte_wrist_depth click_depth
ros2 run mirte_wrist_depth click_depth --ros-args -p patch:=9
```

### Object distance

Distance to a named object: an OWL-ViT open-vocabulary detector finds it in the RGB frame the depth map was computed from, and the depth at the box centre gives the distance. The window shows every box with its distance; the best one is green and is also published.

```bash
ros2 run mirte_wrist_depth object_distance --ros-args -p classes:="['red mug']"
ros2 param set /object_distance classes "['tennis ball']"      # change the prompt while running
```

| Output | Type | |
|---|---|---|
| `/object_distance/point` | `geometry_msgs/PointStamped` | best object, metres, camera frame |
| `/object_distance/distance` | `std_msgs/Float32` | best object, cm |

Parameters: `classes` (prompts), `threshold` (0.15), `model` (`google/owlvit-base-patch32`, or `google/owlv2-base-patch16-ensemble`), `patch_frac` (part of the box the depth median is taken over, 0.2), `depth_topic` and `camera_info_topic` (`/wrist_depth/camera_info`, where the intrinsics come from; until it arrives the distance is the depth `Z` only).

### In the T-FunS3D demo

`mirte_demo.launch.py` includes this launch file (`wrist_depth:=true`, the default; `depth_backend:=` picks the backend). The grasp reads `/wrist_depth/depth` for the object's distance, and the GUI's gripper image shows it per box. See section 6.3 of the T-FunS3D README.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `ModuleNotFoundError: onnxruntime` / `ultralytics` | Install into `~/demo_ws/pylibs` (above) and start through the launch file, or set `PYTHONPATH=~/demo_ws/pylibs`. |
| `no fx: set fx_px or publish camera_info` | Set `fx_px` in `config/params.yaml` (wristdepth only). |
| WristDepth runs on CPU (slow) | The log shows the providers in use: install the Jetson `onnxruntime-gpu` build, not the PyPI one. |
| Segfault in ONNX Runtime | onnxruntime-gpu 1.24 crashes on non-contiguous inputs; `estimator.py` copies the input with `np.ascontiguousarray`, keep that. |
| Model download fails offline | Download the weights first (above); the T-FunS3D container sets `HF_HUB_OFFLINE=1`. |
| Distances are off by a constant factor | Check the intrinsics in `config/params.yaml` and `calib_width` against the calibration. |
