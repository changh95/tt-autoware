# Clean-State QuietBox2 Setup Guide (Phase 1 KITScenes + Phase 2 CARLA 1.0 4-Chip Closed-Loop)

새로 초기화된 **Tenstorrent QuietBox2 (`Ubuntu 24.04 LTS`, Blackhole `p300c` × 2 = 4칩, NVIDIA GPU 없음)** 에서 아래 두 모드를 처음부터 재현하기 위한 전체 설치·다운로드·빌드 가이드입니다.

- **Phase 1 (Chip 0 + Chip 1)**: KITScenes Multimodal 리플레이 (`VisionPilot 3-in-1` vs `AutoE2E Reactive v1.0`)
- **Phase 2 (All 4 Chips: Chip 0 + 1 + 2 & 3)**: On-Box **CARLA 1.0 (UE 5.8) Closed-Loop Dual-Ego** (`Town05_Opt` 6차선 도심 고층빌딩 순환고속도로, 60대 NPC, `tt-raster` + Mesa 26.3.0)

모든 설치·다운로드·패치·빌드 단계는 단일 멱등(idempotent) 스크립트 **`ces-demo/demo-1/scripts/setup_qb2.sh`** 로 자동화되어 있으며, 칩을 열거나 펌웨어를 건드리지 않습니다(100% chip-free).

---

## 1. 사전 호스트 요구사항 (1회 수동 / `sudo`)

`setup_qb2.sh` 실행 전 QuietBox2 OS 레벨에 다음이 준비되어 있어야 합니다.

| 항목 | 검증 기준 (QuietBox2 실측) | 확인 명령 |
| --- | --- | --- |
| **OS / CPU / RAM / Disk** | Ubuntu 24.04 LTS, x86_64 (Ryzen 7 9700X), RAM ≥ 64 GiB, 여유 NVMe **≥ 150 GB** (Phase 2 Forward 소스 빌드 포함 시 **≥ 320 GB**) | `lsb_release -a && df -h ~` |
| **Tenstorrent KMD & FW** | `tenstorrent` KMD `2.9.0`, Blackhole `p300c` FW `19.14.0.0`, `/dev/tenstorrent/0..3` 4개 노드 | `modinfo -F version tenstorrent && ls -l /dev/tenstorrent/` |
| **1 GiB Hugepages** | `/dev/hugepages-1G` 마운트, 여유 1 GiB 페이지 ≥ 4 (권장 16) | `grep hugepages-1G /proc/mounts && cat /sys/kernel/mm/hugepages/hugepages-1048576kB/free_hugepages` |
| **Docker Engine** | 실제 Docker Engine **≥ 25** (podman shim 불가), 현재 사용자 `docker` 그룹 포함 | `docker version` |
| **디스플레이 (부스 X11)** | `HDMI-1` `2560×1440` (또는 `1920×1080`), XWayland `DISPLAY=:0` | `echo "$DISPLAY" && ls /dev/dri` |

> **참고 (커널/펌웨어 주의)**: `tt-kmd` 설치 및 `tt-flash` 펌웨어 업데이트는 반드시 작업자가 터미널에서 직접 수행합니다(스크립트가 자동 실행하지 않음). KMD/FW 버전이 `2.9.0` / `19.14.0.0`과 다르면 `CES_EXPECT_KMD=` / `CES_EXPECT_FW=` 환경 변수로 핀을 재정의할 수 있습니다.

---

## 2. 원커맨드 Clean-State 셋업 (`setup_qb2.sh`)

### Step 0. 저장소 클론 및 현재 상태 감사 (읽기 전용, 칩 미접근)
```bash
mkdir -p ~/experiments && cd ~/experiments
git clone https://github.com/changh95/tt-autoware.git
cd tt-autoware

# 현재 머신에 무엇이 빠져 있는지 1초 만에 확인
ces-demo/demo-1/scripts/setup_qb2.sh --check
```

### Step 1. 목적에 맞는 셋업 프로파일 실행

#### A. Phase 2 전체 (권장: 4-Chip CARLA 1.0 + VisionPilot + AutoE2E, 공식 바이너리 경로)
> Epic Games GitHub 연동 없이 즉시 설치 가능 (~40 GB 다운로드, `tt-metal` + `tt-raster` + Mesa 빌드 ~35분)
```bash
ces-demo/demo-1/scripts/setup_qb2.sh --phase2 --install-apt
```

#### B. Phase 2 최고 성능 경로 (Forward-Shading Shipping 소스 쿠킹: `Town04_Opt` + `Town05_Opt`, 5+ FPS)
> 현재 라이브 부스에서 사용 중인 **5~7 FPS** 고성능 경로입니다.
> **사전 조건**: Epic Games 계정과 연동된 GitHub 계정의 인증(`gh auth login` 또는 GitHub SSH/PAT)이 필요합니다(`CarlaUnreal/UnrealEngine` 비공개 포크 접근용).
```bash
ces-demo/demo-1/scripts/setup_qb2.sh --phase2-fwd --install-apt
```

#### C. Phase 1 전체 (KITScenes Multimodal 리플레이 전용)
> **사전 조건**: [KIT-MRT/KITScenes-Multimodal](https://huggingface.co/datasets/KIT-MRT/KITScenes-Multimodal) 게이트 약관 동의 후 `hf auth login` (또는 `export HF_TOKEN=...`).
```bash
ces-demo/demo-1/scripts/setup_qb2.sh --phase1 --install-apt
```

#### D. Phase 1 + Phase 2 모두 설치 / 특정 단계만 개별 실행
```bash
# Phase 1 + Phase 2(공식 CARLA 1.0 바이너리) 한 번에 설치
ces-demo/demo-1/scripts/setup_qb2.sh --all --install-apt

# 드라이런으로 실행될 명령만 미리 보기 (시스템 변경 0)
ces-demo/demo-1/scripts/setup_qb2.sh --phase2-fwd --dry-run

# 개별 스테이지만 재실행 (멱등)
ces-demo/demo-1/scripts/setup_qb2.sh --stage host --install-apt
ces-demo/demo-1/scripts/setup_qb2.sh --stage python
ces-demo/demo-1/scripts/setup_qb2.sh --stage images
ces-demo/demo-1/scripts/setup_qb2.sh --stage weights
ces-demo/demo-1/scripts/setup_qb2.sh --stage kitscenes --scenes "ba826f49 d96782f8"
ces-demo/demo-1/scripts/setup_qb2.sh --stage ttraster --jobs 16
ces-demo/demo-1/scripts/setup_qb2.sh --stage carla-bin
ces-demo/demo-1/scripts/setup_qb2.sh --stage carla-fwd --jobs 16
ces-demo/demo-1/scripts/setup_qb2.sh --stage verify
```

---

## 3. 설치 아티팩트 및 고정(Pin) 버전 목록

모든 데이터·가중치·빌드 산출물은 **git 저장소 바깥**에 저장됩니다.

| 구성 요소 | 출처 / 고정 버전 (Pin) | 설치 경로 | 예상 크기 | 적용 패치 (`ces-demo/demo-1/patches/`) |
| --- | --- | --- | ---: | --- |
| **tt-model-manager** | `tenstorrent/tt-model-manager@0ca9e40` | `~/ttaw-phase0/src/tt-model-manager` & `~/ttaw-phase0/venv/tt-model` | ~0.2 GB | — |
| **Python Venvs** | Python 3.12 (`uv`): `kitscenes==0.2.0`, `numpy`, `scipy`, `cv2`, `huggingface-hub`, `rosbags`, `carla==1.0` | `~/ttaw-phase0/venv/{kitscenes,carla10}` | ~1.0 GB | — |
| **VisionPilot 3-in-1 이미지** | `changh95/vision_pilot-p150@2c4e3c3` (`tt-model/vision_pilot-p150:99a4c4665281`) | Docker local + `~/.cache/tt-model/vision_pilot-p150` | 6.6 GB | — |
| **AutoE2E Reactive v1.0 이미지** | `changh95/auto_e2e-p150@b272532` (`tt-model/auto_e2e-p150:1b0867ec22d4`) | Docker local + `~/.cache/tt-model/auto_e2e-p150` | 6.5 GB | — |
| **Autoware ROS 2 Humble 이미지** | `ghcr.io/autowarefoundation/autoware:universe-devel-cuda-humble-2.0.0` | Docker local | 36.7 GB | — |
| **모델 가중치** | `AutowareFoundation/auto_speed@cee87c3`, `changh95/auto_steer-p150`, `changh95/auto_drive-p150`, `AutowareFoundation/auto_e2e@881e6a83` (`kitscenes-epoch-5`) | `~/.cache/huggingface/hub` | ~1.5 GB | — |
| **Phase 1 KITScenes 번들** | `KIT-MRT/KITScenes-Multimodal` + `AutowareFoundation/auto_e2e@881e6a83` (`datasets/kitscenes-val/v3.5`) | `~/data/tt-autoware/{kitscenes,auto_e2e/hf_kitscenes_val,ces-kitscenes}` | ~4–10 GB | — |
| **tt-metal (C++ Release)** | `tenstorrent/tt-metal@3973f4fbb0c` (`clang-20`, `WITH_PYTHON_BINDINGS=OFF`) | `~/experiments/tt-metal/build_Release` | ~12 GB | — |
| **tt-raster** | `changh95/tt-raster@f76a123` | `~/experiments/tt-raster/build/core/libttraster.so` | ~1.5 GB | `tt-raster-ue58-blackhole.patch` (BC1–BC7 디코드 캐시, 256 텍스처, `R11G11B10F`, Z-prepass) |
| **Mesa 26.3.0 (`lavapipe`)** | `gitlab.freedesktop.org/mesa/mesa@mesa-26.3.0` (`--llvm`) | `~/experiments/mesa-install-llvm/share/vulkan/icd.d/lvp_icd.x86_64.json` | ~3 GB | `tt-raster` 0001/0002 + `mesa-26.3.0-lavapipe-ue58-ttraster.patch` (UE 5.8 Bindless 메모리 타입 `0x07/0x06/0x0F` & `DISCRETE_GPU`) |
| **CARLA 1.0 공식 배포판** | `downloads.carlasim.com/Linux/{CARLA_1.0,AdditionalMaps_1.0}.tar.gz` | `~/experiments/carla-1.0/server` | ~50 GB | — |
| **CARLA 1.0 Forward Shipping** *(권장)* | `CarlaUnreal/UnrealEngine@ue58-dev-carla` + `carla-simulator/carla@1.0` + `carla-content` (`Town04_Opt` + `Town05_Opt`) | `~/experiments/carla-1.0-src/carla/Build/Package/Carla-1.0-Linux-Shipping` | ~140 GB | `carla-1.0-forward-shading-ttraster.patch` (`r.ForwardShading=1`, Nanite/Lumen/VSM/RT 제거) |

---

## 4. 첫 부팅(JIT 워밍) 및 데모 실행

### Step 1. Chip 0 (VisionPilot) + Chip 1 (AutoE2E) 동시 기동 및 JIT 워밍
> 최초 1회 Cold Boot는 Blackhole JIT 컴파일로 VisionPilot ~90 s, AutoE2E ~180 s 소요됩니다. `~/.cache/tt-model/`에 캐시가 쌓인 뒤에는 ~15–60 s 내 기동됩니다.
```bash
ces-demo/demo-1/scripts/ces_serve.sh preflight all
ces-demo/demo-1/scripts/ces_serve.sh start all --wait 1500
ces-demo/demo-1/scripts/ces_serve.sh health all
ces-demo/demo-1/scripts/ces_serve.sh smoke all
```

### Step 2. Phase 2 실행 — 4-Chip Blackhole CARLA 1.0 Closed-Loop (`Town05_Opt`, Dual-Ego, 60대 트래픽)
```bash
# 로컬 HDMI-1 (2560x1440) 12시간 무중단 부스 모드
DISPLAY=:0 ces-demo/demo-1/scripts/run_ces_phase2.sh \
  --booth \
  --driver dual-ego \
  --map Town05_Opt \
  --traffic 60 \
  --target-speed 12.5 \
  --postprocess \
  --unload-foliage \
  --cam-preset fast \
  --quality-level Low \
  --size 2560x1440
```

> **참고**: `run_ces_phase2.sh`는 `~/experiments/carla-1.0-src/carla/Build/Package/Carla-1.0-Linux-Shipping/CarlaUnreal.sh`가 존재하면 자동으로 **Forward-Shading Shipping (5+ FPS)** 을 선택하고, 없으면 `~/experiments/carla-1.0/server` 공식 배포판으로 자동 폴백합니다.

### Step 3. (선택) 원격 Mac/브라우저 실시간 시청 (Tailscale MJPEG 스트리밍)
```bash
# 1) 현재 실행 중인 Phase 2 런 디렉터리 확인 및 스트리머 연결 (RViz 재시작 없음!)
RUN_DIR="$(ls -td ~/ttaw-phase0/ces-demo/logs/runs/ces_phase2_* | head -n1)"
cp ces-demo/demo-1/scripts/live_stream_node.py "$RUN_DIR/live_stream_node.py"
docker exec -d ttaw-ces-viz bash -lc \
  "source /opt/ros/humble/setup.bash && python3 -B /ces_out/live_stream_node.py /ces_out/live_stream.jpg >/ces_out/live_streamer.log 2>&1"
mkdir -p ~/ttaw-phase0/ces-demo/videos
ln -sfn "$RUN_DIR/live_stream.jpg" ~/ttaw-phase0/ces-demo/videos/live_latest.jpg

# 2) Tailscale 전용 HTTP/MJPEG 서버 실행 (자동으로 tailscale ip -4 바인딩)
nohup python3 -B ces-demo/demo-1/scripts/serve_tailscale.py "" 8765 ~/ttaw-phase0/ces-demo/videos \
  >/tmp/ces_tailscale_http.log 2>&1 &

# 브라우저에서 열기: http://<TAILSCALE_IP>:8765/live
```

### Step 4. Phase 1 실행 — KITScenes Multimodal 리플레이 (`ba826f49`, `d96782f8`)
```bash
DISPLAY=:0 ces-demo/demo-1/scripts/run_ces_demo.sh --booth --size 2560x1440
```

---

## 5. 안전한 종료 및 칩 보호 수칙

- **절대 금지**: `kill -9`, `docker kill`, `tt-smi -r`, 무인 `tt-flash` / `tt update`.
- **Phase 2 CARLA + RViz2 정상 종료** (Chip 0/1 서버는 계속 유지):
  ```bash
  pkill -TERM -f "run_ces_phase2.sh" || true
  pkill -TERM -f "CarlaUnreal-Linux-Shipping" || true
  ```
- **Chip 0 & Chip 1 모델 서버 정상 종료** (SIGTERM + 120s grace):
  ```bash
  ces-demo/demo-1/scripts/ces_serve.sh stop all
  ces-demo/demo-1/scripts/ces_serve.sh status all
  ```
- **`~/.config/tt-raster/host.env` 격리 확인**: `TT_RASTER_ALLOWED_NODES="2,3"` 및 `TT_VISIBLE_DEVICES=2,3`가 유지되므로 CARLA 1.0이 Chip 0/1을 열지 않습니다.

---

## 6. Clean-State 트러블슈팅

| 증상 | 원인 | 해결 방법 |
| --- | --- | --- |
| `kitscenes download` 401/403 오류 | `KIT-MRT/KITScenes-Multimodal` 게이트 약관 미동의 또는 HF 미인증 | HuggingFace 웹에서 약관 동의 후 `~/ttaw-phase0/venv/kitscenes/bin/hf auth login` 실행 |
| `carla-fwd`에서 `CarlaUnreal/UnrealEngine` clone 실패 | Epic Games-GitHub 계정 미연동 | [Unreal Engine on GitHub](https://www.unrealengine.com/en-US/ue-on-github) 연동 후 SSH/PAT 인증, 또는 `--stage carla-bin` 공식 배포판 사용 |
| `ces_serve.sh preflight`에서 `kmd` / `tt-smi` 버전 불일치 | 새 QB2 호스트의 KMD/FW가 `2.9.0` / `19.14.0.0`과 다름 | `CES_EXPECT_KMD= CES_EXPECT_FW= ces-demo/demo-1/scripts/ces_serve.sh start all --wait` (또는 `ces_demo.ini` `[platform]` 갱신) |
| X11 `cannot open display :0` | 컨테이너 X11 접근 권한 미허용 | 호스트 데스크톱 세션에서 `xhost +local:docker` 실행, 또는 `XAUTHORITY` 확인 |
| AMD iGPU `/dev/dri` OpenGL 오류 | 호스트 커널 AMDGPU ↔ 컨테이너 Mesa 버전 불일치 | `--gl software` 옵션 추가 (`llvmpipe` 자동 폴백) |
