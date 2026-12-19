# QuietBox2 CES Demo — VisionPilot 3-in-1 vs AutoE2E (Autoware + RViz 분할 화면)

Tenstorrent **QuietBox2 (`tt-quietbox`)** 위에서 NVIDIA GPU 없이 **Autoware (ROS 2 Humble) + RViz 좌/우 분할 실시간 멀티모델 추론 데모**를 구동하기 위한 **CES 데모 전용 독립 디렉터리**입니다.

> **CES 데모 전용 범위 (Scope Isolation)**
> 이 디렉터리(`ces-demo/`)는 기존 Phase 0–5 Autoware TensorRT 백엔드 전환 작업(`config/autoware_tt.ini`, `overlay/`, `scripts/tt/ttserve.sh` 등)과 **완전히 분리**되어 있습니다. CES 전시에 필요한 설정, 멀티칩 서버 오케스트레이션, KITScenes 리플레이/추론 ROS 2 노드, 좌/우 분할 RViz 레이아웃 및 칩-프리 단위 테스트만 포함합니다.

---

## 1. 플랫폼 스펙 및 QuietBox2 4칩 배치 (`p300c` × 2)

| 항목 | QuietBox2 (`tt-quietbox`) 사양 |
| --- | --- |
| **CPU / RAM / Storage** | AMD Ryzen 7 9700X (8C/16T) · 249 GiB RAM · 3.3 TB 여유 NVMe |
| **Tenstorrent NPU** | **Blackhole 4칩** (`p300c` 듀얼칩 보드 2장: `/dev/tenstorrent/0..3`) |
| **KMD / FW / Hugepages** | KMD `2.9.0` · FW `19.14.0.0` · 1 GiB Hugepages × 16 (`/dev/hugepages-1G`) |
| **컨테이너 / 그래픽** | Docker `29.9.2` · **NVIDIA GPU 없음** (AMD Radeon iGPU → `HDMI-1` `2560×1440`, Wayland + XWayland `DISPLAY=:0`) |
| **데이터셋** | **KITScenes Multimodal v2.0.0** (`KIT-MRT/KITScenes-Multimodal`, 기본 장면: `ba826f49` 프랑크푸르트 간선도로, `d96782f8` 프랑크푸르트 교차로 회전 + 검증된 12개 val 장면) |

### 칩 할당 전략 (Board 0: Phase 1 AI 추론 / Board 1: Phase 2 시뮬레이터 전용)

| 패널 | 모델 | HF 패키지 핀 | 보드 / 칩 | 예비(Failover) | 포트 / 컨테이너 | 실측 성능 (QuietBox2 `p300c`) |
| --- | --- | --- | --- | --- | --- | --- |
| **LEFT** | **VisionPilot 3-in-1** (AutoSteer 2.0 + AutoSpeed 2.0 + AutoDrive) | `changh95/vision_pilot-p150@2c4e3c3` (`tt-model/vision_pilot-p150:99a4c4665281`) | **Board 0 / Chip 0** (`/dev/tenstorrent/0`) | Board 1 / Chip 2 | `:20000` / `tt-ces-vision-pilot` | **device p50 ~8.4 ms** (~119 FPS cap, `eth` `12×10`) |
| **RIGHT** | **AutoE2E Reactive v1.0** (6-Cam BEV + Lanelet2 + GRU) | `changh95/auto_e2e-p150@b272532` (`tt-model/auto_e2e-p150:1b0867ec22d4`) | **Board 0 / Chip 1** (`/dev/tenstorrent/1`) | Board 1 / Chip 3 | `:20001` / `tt-ces-auto-e2e` | **device p50 ~490 ms** (~2.04 Hz, `eth` `12×10`, 2 CQ) |
| **Phase 2** | **CARLA 1.0 + `tt-raster`** *(조사 완료: `PHASE2_CARLA_TTRASTER_RESEARCH.md`)* | — | **Board 1 / Chip 2 & 3** (`/dev/tenstorrent/2,3`) | — | Phase 2 전용 예약 | Phase 1 검증 후 착수 |

- **Board 0 (`Chip 0 + Chip 1`) 동시 서빙 검증 완료**: `--ipc host` 환경에서 호스트 마이너 번호(`/dev/tenstorrent/<N>:/dev/tenstorrent/<N>`)를 유지하고 컨테이너 내부 `TT_METAL_VISIBLE_DEVICES=0`으로 바인딩해 UMD `/dev/shm` 뮤텍스 충돌 없이 `eth` 디스패치 동시 실행 확인 (교차 칩 간섭 0).
- **Per-chip flock 격리**: 각 칩은 독립 락 파일(`/tmp/ttaw-ces-chip0.lock`, `/tmp/ttaw-ces-chip1.lock`)을 사용하므로 두 모델 서버가 서로 차단하지 않고 동시에 기동·운영됩니다.

---

## 2. 단일 네이티브 Autoware + RViz2 통합 화면 설계 (`2560×1440` / `1920×1080`)

**단 1개의 순수 네이티브 Autoware `rviz2` 창**(`ces_unified.rviz` + 다크 Qt 스타일시트 `rviz_ces_dark.qss`) 안에 4개 영역을 통합했습니다. Qt5 `QMainWindow` 4-코너 설정(`corners = (4, 2, 8, 8)`)을 직접 직렬화해 별도 래퍼 창 없이 단일 창으로 동작하며, `visionpilot` / `autoe2e` / `compare` / `player` 4개 독립 OS 프로세스로 분리해 GIL 경합과 스터터링을 제거했습니다.

```text
+------------------------------------------+------------------------------------------+
| LEFT-TOP Dock (1274x650)                 | RIGHT Dock (1280x1284)                   |
| VisionPilot 2D (Chip 0, HF Style)        | AutoE2E Reactive v1.0 (Chip 1, HF Style) |
| - 54-deg Front Cam + Green 2m Corridor   | - Front Cam + Green 5s/6.4s + Dashed GT  |
| - Clean AutoSpeed Boxes + Red L1 CIPO    | - 6-Cam Surround Grid (10 Hz Smooth!)    |
| - 15s Curvature Plot + Steering Dial     | - Tall 14-ch HD Map + Route + BEV Plan   |
|------------------------------------------| - 6.4s Ego-Motion History Sparklines     |
| LEFT-BOTTOM Central 3D (1274x628)        |   (Speed / Accel / Yaw & Curv)           |
| Native Autoware 3D RViz2 (OpenGL 4.6)    |   + Live Green Device ms / FPS Pill      |
| - Lexus Ego + Green 2m Corridor          |                                          |
| - 3D CIPO / L1/L2/L3 Boxes + GT Path     |                                          |
+------------------------------------------+------------------------------------------+
| BOTTOM Dock (Full Width 2560x150) — Live Comparison: VisionPilot vs AutoE2E         |
| [1. Blackhole Compute] [2. Path Err vs Human (5-30m)] [3. Steer & VP<->AE] [4. Cap] |
+-------------------------------------------------------------------------------------+
```

> `1920×1080` 디스플레이 폴백 시 `--size 1920x1080` 옵션으로 좌/우 각 `960×1080`으로 자동 비례 스케일링됩니다.

### ROS 2 토픽 구성

| 영역 | 토픽 | 메시지 타입 | 설명 |
| --- | --- | --- | --- |
| **공통** | `/tf`, `/tf_static` | `tf2_msgs/TFMessage` | 30 Hz Catmull-Rom 보간 `map→base_link`, 카메라 정적 TF |
| **공통** | `/ces/ego_marker`, `/ces/logged_path` | `MarkerArray`, `nav_msgs/Path` | 경량화 Lexus `.dae` 메쉬, 5.0 s 실주행 GT 경로 |
| **LEFT (VP)** | `/ces/vp/trajectory` | `autoware_planning_msgs/Trajectory` | AutoSteer RANSAC 피팅 경로 (`map`) |
| **LEFT (VP)** | `/ces/vp/path_markers`, `/ces/vp/cipo_markers` | `visualization_msgs/MarkerArray` | 2 m 녹색 코리더, 웨이포인트, L1/L2/L3 3D CIPO 박스 + 거리 |
| **LEFT (VP)** | `/ces/vp/debug/front_image` | `sensor_msgs/Image` (`bgr8`) | 전방 카메라 오버레이(코리더, CIPO, 조향각 다이얼, 거리 바) |
| **LEFT (VP)** | `/ces/vp/overlay_title`, `/ces/vp/overlay` | `rviz_2d_overlay_msgs/OverlayText` | 좌측 타이틀 및 실시간 지연/FPS HUD |
| **RIGHT (AE)** | `/ces/ae/trajectory`, `/ces/ae/plan_markers` | `Trajectory`, `MarkerArray` | 6.4 s 궤적 (0–5 s 실선/리본 + 5–6.4 s 반투명 연장) |
| **RIGHT (AE)** | `/ces/ae/map_cloud`, `/ces/ae/route_cloud` | `sensor_msgs/PointCloud2` | 14-ch Lanelet2 HD 맵 및 2-ch 내비게이션 경로 코리더 |
| **RIGHT (AE)** | `/ces/ae/debug/front_image`, `/ces/ae/debug/cameras` | `sensor_msgs/Image` (`bgr8`) | 전방 궤적 투영 뷰 + 6카메라 모자이크 & 미니 BEV 맵 |
| **RIGHT (AE)** | `/ces/ae/overlay_title`, `/ces/ae/overlay` | `rviz_2d_overlay_msgs/OverlayText` | 우측 타이틀 및 실시간 지연/Hz/ADE·FDE HUD |

---

## 3. 디렉터리 구조

```text
ces-demo/
├── README.md                          # 이 문서 (CES 데모 개요, 칩 배치, 화면 설계, 운영 가이드)
├── PLAN.md                            # Phase 1 마일스톤(M0-M5), 합격 기준, 리스크 및 부스 안정성 계획
├── PHASE2_CARLA_TTRASTER_RESEARCH.md  # Phase 2: CARLA 1.0 + tt-raster (Chip 2 & 3) 정밀 조사 보고서
├── config/
│   ├── ces_demo.ini                   # CES 데모 단일 설정 파일 (HF 핀, 칩/포트, 장면, 디스플레이, 12h 부스)
│   └── cyclonedds_ces.xml             # Autoware 컨테이너 내부 루프백 멀티캐스트 CycloneDDS 설정
├── scripts/
│   ├── ces_config.py                  # stdlib 전용 설정 로더 및 검증 CLI
│   ├── ces_serve.sh                   # 멀티칩 대응 서버 매니저 (per-chip flock, loopback + ttaw, graceful SIGTERM)
│   ├── prepare_kitscenes.py           # KITScenes + AutoE2E v3.5 10 Hz 동기화 번들 추출기 (RQ 캘리브레이션)
│   ├── ces_rviz_lib.py                # 단일 네이티브 RViz2 생성, VP/AE HF 패널 + 4카드 비교 바, Lexus 경량화
│   ├── ces_replay_node.py             # 분리 프로세스 ROS 2 노드 (player / visionpilot / autoe2e / compare)
│   └── run_ces_demo.sh                # 원커맨드 런처 (--booth 12h 모드, --x11, --record, --loop, --watchdog)
└── tests/
    └── test_ces_demo.py               # 칩·Docker·numpy 불필요 단위 테스트 모음 (19개 통과)
```

---

## 4. End-to-End 퀵스타트

### Step 0. 설정 검증 및 Dry-Run (칩/Docker 미접근)
```bash
python3 -B ces-demo/scripts/ces_config.py check
python3 -B ces-demo/scripts/ces_config.py show
python3 -B ces-demo/tests/test_ces_demo.py
ces-demo/scripts/ces_serve.sh start all --dry-run
ces-demo/scripts/run_ces_demo.sh --x11 --loop --dry-run
```

### Step 1. 두 모델 서버 동시 기동 및 스모크 테스트 (QuietBox2 bring-up 완료 후)
```bash
# Docker 브리지 네트워크 생성(최초 1회)
docker network inspect ttaw >/dev/null 2>&1 || docker network create ttaw

# 사전 점검 (Chip 0 & Chip 2 독립 확인)
ces-demo/scripts/ces_serve.sh preflight all

# VisionPilot (Chip 0, :20000) + AutoE2E (Chip 2, :20001) 동시 기동
# (p300c에서 ETH 디스패치 충돌 시 --dispatch worker 추가)
ces-demo/scripts/ces_serve.sh start all --wait 1500

# 헬스 및 내장 스모크 테스트 확인
ces-demo/scripts/ces_serve.sh health all
ces-demo/scripts/ces_serve.sh smoke all
```

### Step 2. 12시간 무중단 부스 라이브 실행 (`HDMI-1` `2560×1440`)
```bash
# 권장: --booth (= --x11 --loop --watchdog + systemd/GNOME 화면 절전 방지 + 5개 프로세스/양쪽 서버 자동 복구)
DISPLAY=:0 ces-demo/scripts/run_ces_demo.sh --booth --size 2560x1440

# 데이터셋 다운로드 전 파이프라인 동작 확인(내장 Synthetic 장면)
DISPLAY=:0 ces-demo/scripts/run_ces_demo.sh \
  --x11 --synthetic --loop --size 2560x1440
```

### Step 3. 오프라인 MP4 녹화 (Xvfb + ffmpeg)
```bash
ces-demo/scripts/run_ces_demo.sh \
  --record --size 2560x1440 --fps 30 --scenes "ba826f49 d96782f8"
# 결과물: $CES_HOME/logs/runs/ces_<UTC>/ces_demo.mp4
```

### Step 4. 안전한 정상 종료
```bash
ces-demo/scripts/ces_serve.sh stop all
ces-demo/scripts/ces_serve.sh status all
```

---

## 5. 전시 부스 운영 체크리스트

### 개장 전 점검 (매일 아침, ~5분)
- [ ] **호스트 상태**: `free -h`, `df -h` (여유 공간 ≥ 80 GB), `/dev/hugepages-1G` 여유 페이지 ≥ 2 확인
- [ ] **디스플레이**: `HDMI-1` `2560×1440` 해상도, 화면 절전/잠금 비활성화 확인 (`xset s off -dpms` 또는 GNOME 전원 설정)
- [ ] **모델 서버**: `ces_serve.sh status all` 및 `ces_serve.sh health all` → 양쪽 모두 `status=ok`, `orphan=no`
- [ ] **실시간 레이턴시 확인**:
  - 좌측 VisionPilot: API ~9–15 ms (10 Hz 리플레이 대비 충분한 여유, 스킵 0)
  - 우측 AutoE2E: API ~490–530 ms (2 Hz 리플레이 기준 실시간 추종)
- [ ] **출처/저작권 표기 확인**: 데모 화면/배너에 **KITScenes Multimodal (`https://kitscenes.com`)** 및 Autoware Foundation 출처 표기 유지 (법무 확인 완료 여부 재확인)

### 장애 대응 안전 수칙 (절대 금지 사항)
1. **절대 `kill -9`, `docker kill`, `tt-smi -r`을 임의로 실행하지 마세요.**
   - 서버가 부팅(JIT 컴파일) 중일 때 강제 종료하면 Blackhole 칩이 행(hang) 상태에 빠질 수 있습니다.
   - 반드시 `ces_serve.sh stop <vision-pilot|auto-e2e|all>`을 사용하세요 (부팅 완료 대기 후 `SIGTERM` + 120초 grace).
2. **단일 칩 이상 시 예비 칩(Failover) 즉시 전환**:
   - VisionPilot (Chip 0 이상 시 Chip 1 전환):
     `ces_serve.sh stop vision-pilot && ces_serve.sh start vision-pilot --chip 1 --wait`
   - AutoE2E (Chip 2 이상 시 Chip 3 전환):
     `ces_serve.sh stop auto-e2e && ces_serve.sh start auto-e2e --chip 3 --wait`
3. **RViz 렌더링 이상(AMD DRI Mesa 불일치 시)**:
   - `--gl software` 옵션으로 즉시 `llvmpipe` 소프트웨어 GL 폴백 실행 (16스레드 Ryzen 7 9700X + 경량화 Lexus 메쉬로 안정 동작).
