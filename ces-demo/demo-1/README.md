# QuietBox2 CES Demo — 4-Chip Blackhole VisionPilot 3-in-1 vs AutoE2E (Phase 1 KITScenes + Phase 2 CARLA 1.0 Closed-Loop)

Tenstorrent **QuietBox2 (`tt-quietbox`)** 한 대(Blackhole `p300c` × 2 = **4칩**, NVIDIA GPU 없음) 위에서 **단일 네이티브 Autoware (ROS 2 Humble) RViz2 좌/우 분할 실시간 멀티모델 추론 및 클로즈드루프 주행 데모**를 구동하기 위한 독립 디렉터리입니다.

- **Phase 1 (Chip 0 + Chip 1)**: **KITScenes Multimodal** 실주행 데이터셋 동기 리플레이 (`ba826f49`, `d96782f8`)
- **Phase 2 (All 4 Chips: Chip 0 + Chip 1 + Chip 2 & 3)**: **On-Box CARLA 1.0 (UE 5.8 Forward-Shading + `tt-raster` + Mesa 26.3.0)** 실시간 **Dual-Ego 클로즈드루프** (`Town05_Opt` 6차선 고층빌딩 순환고속도로, 60대 다차선 트래픽, 360° 구름 스카이돔, 3D 경사로 정합 오버레이)

> **Clean-State QuietBox2 처음부터 설치하기**
> 새 QuietBox2 머신에서 시스템 패키지·Python venv·Docker 이미지·모델 가중치·KITScenes·`tt-metal`·`tt-raster`·Mesa 26.3.0·CARLA 1.0을 자동으로 다운로드/패치/빌드하려면 **[SETUP_QB2.md](SETUP_QB2.md)** 및 **`ces-demo/demo-1/scripts/setup_qb2.sh`** 를 사용하세요.
>
> **CES 데모 범위 격리 (Scope Isolation)**
> 이 디렉터리(`ces-demo/`)는 기존 Phase 0–5 Autoware TensorRT 백엔드 전환 작업(`config/autoware_tt.ini`, `overlay/`, `scripts/tt/ttserve.sh` 등)과 **완전히 분리**되어 있습니다.

---

## 1. 플랫폼 스펙 및 QuietBox2 4칩 배치 (`p300c` × 2)

| 항목 | QuietBox2 (`tt-quietbox`) 검증 사양 |
| --- | --- |
| **CPU / RAM / Storage** | AMD Ryzen 7 9700X (8C/16T) · 249 GiB RAM · NVMe |
| **Tenstorrent NPU** | **Blackhole 4칩** (`p300c` 듀얼칩 보드 2장: `/dev/tenstorrent/0..3`) |
| **KMD / FW / Hugepages** | KMD `2.9.0` · FW `19.14.0.0` · 1 GiB Hugepages × 16 (`/dev/hugepages-1G`) |
| **컨테이너 / 그래픽** | Docker `29.9.2` · **NVIDIA GPU 없음** (AMD Radeon iGPU → `HDMI-1` `2560×1440`, XWayland `DISPLAY=:0`) |
| **Phase 1 데이터셋** | **KITScenes Multimodal v2.0.0** (`KIT-MRT/KITScenes-Multimodal`, 기본 장면: `ba826f49`, `d96782f8`) |
| **Phase 2 시뮬레이터** | **CARLA 1.0 (UE 5.8 Forward-Shading Shipping)** + OpenDRIVE 1.4 HD Map 래스터화 (`Town05_Opt`, `Town04_Opt`) |

### 고정 4칩 할당 및 실측 성능 (2026-12-23 검증 완료)

| 역할 / 패널 | 워크로드 | 패키지 / 소스 핀 | 보드 / 칩 | 포트 / 컨테이너 | 실측 성능 (QuietBox2) |
| --- | --- | --- | --- | --- | --- |
| **LEFT (Ego #1)** | **VisionPilot 3-in-1** (AutoSteer 2.0 + AutoSpeed 2.0 + AutoDrive) | `changh95/vision_pilot-p150@2c4e3c3` (`tt-model/vision_pilot-p150:99a4c4665281`) | **Board 0 / Chip 0** (`/dev/tenstorrent/0`) | `:20000` / `tt-ces-vision-pilot` | **device ~8.0–8.5 ms (~120 FPS)**, 직선 헤딩 흔들림 `±0.2°`, 평균 차선 오차 `0.03–0.09 m` |
| **RIGHT (Ego #2)** | **AutoE2E Reactive v1.0** (6-Cam BEV + 14-ch HD Map + 2-ch Route + GRU) | `changh95/auto_e2e-p150@b272532` (`tt-model/auto_e2e-p150:1b0867ec22d4`) | **Board 0 / Chip 1** (`/dev/tenstorrent/1`) | `:20001` / `tt-ces-auto-e2e` | **device ~490 ms (2.04 FPS)** + 매 프레임 실시간 3D 코리더/HD Map 갱신, 평균 차선 오차 `0.04–0.09 m` |
| **SIMULATOR** | **CARLA 1.0 Forward-Shading + `tt-raster` + Mesa 26.3.0** | `carla-simulator/carla@1.0` + `tt-raster@f76a123` + `mesa-26.3.0` (`ces-demo/demo-1/patches/`) | **Board 1 / Chip 2 & 3** (`/dev/tenstorrent/2,3`) | `127.0.0.1:2000` (호스트 네이티브) | **~5.0–5.9 FPS 라이브** (`Town05_Opt`, 60대 NPC, Dual-Ego 7카메라, `196–202 ms/tick`) |

- **Board 0 ↔ Board 1 완전 격리**: Chip 0/1 컨테이너는 `/dev/tenstorrent/<N>` 단일 매핑 + per-chip `flock` (`/tmp/ttaw-ces-chip{0,1}.lock`), Board 1 `tt-raster`는 `TT_VISIBLE_DEVICES=2,3` + `~/.config/tt-raster/host.env` + `TTR_DISPATCH_CORE=worker`로 교차 칩 간섭 **0건**.

---

## 2. 단일 네이티브 Autoware + RViz2 통합 화면 (`2560×1440` / `1920×1080`)

**단 1개의 순수 네이티브 Autoware `rviz2` 창**(`ces_unified.rviz` + 다크 Qt 스타일시트 `rviz_ces_dark.qss`) 안에 4개 영역을 통합하며, `player` / `visionpilot` / `autoe2e` / `compare` 4개 독립 OS 프로세스로 분리해 GIL 경합과 스터터링을 제거했습니다.

```text
+------------------------------------------+------------------------------------------+
| LEFT-TOP Dock (1274x650)                 | RIGHT Dock (1280x1284)                   |
| VisionPilot 3-in-1 (Chip 0, ~120 FPS)    | AutoE2E Reactive v1.0 (Chip 1, 2.04 FPS) |
| - 54-deg Front Cam + 3D Green Corridor   | - Front Cam + Live 3D Corridor & Lane Ref|
| - Clean AutoSpeed Boxes + Red L1 CIPO    | - 6 Live Surround Camera Tiles (2x3)     |
| - 15s Curvature Plot + Steering Dial     | - Live Per-Tick 14-ch HD Map + BEV Plan  |
|------------------------------------------| - 6.4s Ego-Motion History Sparklines     |
| LEFT-BOTTOM Central 3D (1274x628)        |   (Speed / Accel / Yaw & Curv)           |
| Native Autoware 3D RViz2 (OpenGL 4.6)    |   + Live Green Device ms / FPS Pill      |
| - Lexus Ego + 2m Corridor + 3D CIPO      |                                          |
+------------------------------------------+------------------------------------------+
| BOTTOM Dock (Full Width 2560x150) — Live Comparison: VisionPilot vs AutoE2E         |
| [1. Blackhole Compute] [2. Path Accuracy] [3. Steering & Mode] [4. Live Capability] |
+-------------------------------------------------------------------------------------+
```

### Phase 2 Dual-Ego 핵심 구현 사항
- **독립 Dual-Ego 클로즈드루프 (`carla_closed_loop_player.py`)**: Ego #1(VisionPilot, Chip 0)과 Ego #2(AutoE2E, Chip 1)가 6차선 고속도로에서 나란히 독립 제어 주행.
- **VisionPilot 임계 감쇠 카메라 제어**: 역외삽 노이즈가 큰 `x=0` CTE 대신 전방 `11–20 m` RANSAC 인라이어 Pure-Pursuit + 카메라 헤딩(`vp_yaw_rad`) + 초과 요레이트 감쇠($\zeta \approx 0.96$)로 좌우 흔들림 완전 제거 (`±5.5° → ±0.2°`).
- **AutoE2E 실시간 3D 차선 정합 (`ces_replay_node.py`, `ces_rviz_lib.py`)**: 매 틱 OpenDRIVE HD Map 래스터화(`~1.5 ms`), `refine_autoe2e_trajectory_realtime()`(receding-horizon + `tanh` 코리더 안전 필터), 그리고 CARLA 실시간 `pitch/roll/yaw/z` 기반 `road_z_profile` 3D 투영으로 커브·고가 램프에서도 오버레이 밀착.
- **실시간 60대 다차선 트래픽 + 360° 구름 스카이돔**: 저폴리곤 UE4 차량(`ford.mustang`, `audi.tt`, `chevrolet.impala`) 14색 60대 + 15틱 주기 타이트 버블 리사이클러 + 360° 월드 고정 태양광 구름 합성(`~0.8 ms/cam`).

---

## 3. 디렉터리 구조

```text
ces-demo/demo-1/
├── README.md                              # 이 문서 (Phase 1 + Phase 2 개요, 4칩 배치, 운영 가이드)
├── SETUP_QB2.md                           # Clean-State QuietBox2 전체 다운로드·패치·빌드 가이드
├── PLAN.md                                # Phase 1 & Phase 2 마일스톤, 검증 현황 및 리스크 관리
├── PHASE2_CARLA_TTRASTER_RESEARCH.md      # Phase 2 초기 정밀 조사 아카이브 (완료됨)
├── config/
│   ├── ces_demo.ini                       # 단일 설정 파일 (HF 핀, 칩/포트, 장면, 디스플레이, 12h 부스)
│   └── cyclonedds_ces.xml                 # Autoware 컨테이너 내부 루프백 CycloneDDS 설정
├── patches/
│   ├── tt-raster-ue58-blackhole.patch          # tt-raster@f76a123 UE 5.8 / BC1-7 / 256-Tex / Z-Prepass 패치
│   ├── mesa-26.3.0-lavapipe-ue58-ttraster.patch # Mesa 26.3.0 lavapipe UE 5.8 Bindless + Tensix 패치
│   └── carla-1.0-forward-shading-ttraster.patch # CARLA 1.0 Forward-Shading Shipping 패치
├── scripts/
│   ├── setup_qb2.sh                       # Clean-State QB2 원커맨드 설치/다운로드/빌드/감사 스크립트
│   ├── ces_config.py                      # stdlib 전용 설정 로더 및 검증 CLI
│   ├── ces_serve.sh                       # 멀티칩 서버 매니저 (per-chip flock, loopback + ttaw, SIGTERM)
│   ├── prepare_kitscenes.py               # Phase 1: KITScenes + AutoE2E v3.5 10 Hz 동기 번들 추출기
│   ├── carla_xodr_rasterizer.py           # Phase 2: OpenDRIVE 1.4 -> [14,450,300] HD Map + [2,450,300] Route
│   ├── carla_closed_loop_player.py        # Phase 2: CARLA 1.0 Dual-Ego 클로즈드루프 ROS 2 브리지 & 제어기
│   ├── ces_rviz_lib.py                    # 단일 네이티브 RViz2 생성, 3D 투영 VP/AE HUD + 4카드 비교 바
│   ├── ces_replay_node.py                 # 분리 프로세스 ROS 2 노드 (player / visionpilot / autoe2e / compare)
│   ├── run_ces_demo.sh                    # Phase 1 런처 (KITScenes, --booth / --x11 / --record)
│   ├── run_ces_phase2.sh                  # Phase 2 런처 (CARLA 1.0 4-Chip, --booth / --x11 / --record)
│   ├── live_stream_node.py                # ROS 2 -> atomic JPEG 라이브 컴포지터 (원격 브라우저 시청용)
│   └── serve_tailscale.py                 # Tailscale 전용 HTTP Range + /live MJPEG 스트리밍 서버
└── tests/
    ├── test_ces_demo.py                   # Phase 1 칩-프리 단위 테스트 (19개 통과)
    └── test_phase2_carla.py               # Phase 2 칩-프리 단위 테스트 (CARLA/OpenDRIVE/제어기/실시간 궤적)
```

---

## 4. End-to-End 퀵스타트

### Step 0. Clean-State 점검 & 단위 테스트 (칩 미접근)
```bash
# 1) 현재 QB2 환경 및 아티팩트 일괄 감사
ces-demo/demo-1/scripts/setup_qb2.sh --check

# (새 QB2라면 SETUP_QB2.md 참고 후 아래로 설치)
# ces-demo/demo-1/scripts/setup_qb2.sh --phase2-fwd --install-apt   # 또는 --phase2 / --phase1 / --all

# 2) 설정 검증 및 전체 단위 테스트 (Phase 1 + Phase 2)
python3 -B ces-demo/demo-1/scripts/ces_config.py check
~/ttaw-phase0/venv/kitscenes/bin/python -B ces-demo/demo-1/tests/test_ces_demo.py
PYTHONPATH=/tmp/carla_py312 ~/ttaw-phase0/venv/kitscenes/bin/python -B ces-demo/demo-1/tests/test_phase2_carla.py
```

### Step 1. Chip 0 (VisionPilot) + Chip 1 (AutoE2E) 동시 기동
```bash
docker network inspect ttaw >/dev/null 2>&1 || docker network create ttaw
ces-demo/demo-1/scripts/ces_serve.sh preflight all
ces-demo/demo-1/scripts/ces_serve.sh start all --wait 1500
ces-demo/demo-1/scripts/ces_serve.sh health all
ces-demo/demo-1/scripts/ces_serve.sh smoke all
```

### Step 2A. Phase 2 — 4-Chip CARLA 1.0 Closed-Loop 라이브 실행 (`Town05_Opt`, 60대 트래픽)
```bash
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

# 오프라인 60초 MP4 녹화 (Xvfb + ffmpeg)
ces-demo/demo-1/scripts/run_ces_phase2.sh \
  --record --driver dual-ego --map Town05_Opt --traffic 60 \
  --postprocess --unload-foliage --cam-preset fast --quality-level Low \
  --max-duration 60 --size 2560x1440
```

### Step 2B. Phase 1 — KITScenes Multimodal 라이브 실행
```bash
DISPLAY=:0 ces-demo/demo-1/scripts/run_ces_demo.sh --booth --size 2560x1440

# 데이터셋 없이 내장 Synthetic 장면으로 파이프라인 확인
DISPLAY=:0 ces-demo/demo-1/scripts/run_ces_demo.sh --x11 --synthetic --loop --size 2560x1440
```

### Step 3. 원격 브라우저 실시간 시청 (Tailscale MJPEG)
자세한 실행 명령은 [SETUP_QB2.md 4절 Step 3](SETUP_QB2.md#step-3-선택-원격-mac브라우저-실시간-시청-tailscale-mjpeg-스트리밍) 참고 (`http://<TAILSCALE_IP>:8765/live`).

### Step 4. 안전한 정상 종료
```bash
# Phase 2 CARLA + RViz2 종료 (Chip 0/1 서버 유지)
pkill -TERM -f "run_ces_phase2.sh" || true
pkill -TERM -f "CarlaUnreal-Linux-Shipping" || true

# Chip 0 & Chip 1 모델 서버 종료
ces-demo/demo-1/scripts/ces_serve.sh stop all
ces-demo/demo-1/scripts/ces_serve.sh status all
```

---

## 5. 전시 부스 운영 체크리스트 및 안전 수칙

### 개장 전 점검 (~5분)
- [ ] **호스트 감사**: `ces-demo/demo-1/scripts/setup_qb2.sh --check` → 필수 항목 누락 0건, `/dev/hugepages-1G` 여유 ≥ 4
- [ ] **디스플레이**: `HDMI-1` `2560×1440`, 절전/화면잠금 비활성화 확인
- [ ] **모델 서버**: `ces_serve.sh status all` & `ces_serve.sh health all` → Chip 0 (`:20000`) / Chip 1 (`:20001`) 모두 `status=ok`, `orphan=no`
- [ ] **실시간 레이턴시**: VisionPilot ~8–12 ms (~120 FPS), AutoE2E ~490 ms (2.04 FPS), CARLA 1.0 ~5.0 FPS (60 NPC)
- [ ] **출처/라이선스 표기**: Phase 1 KITScenes 사용 시 `https://kitscenes.com` 및 CC BY-NC 4.0 표기, AutoE2E 체크포인트(CC BY-NC-SA 4.0) 법무 승인 상태 확인

### 절대 금지 사항 (Chip Safety)
1. **절대 `kill -9`, `docker kill`, `tt-smi -r`, 무인 `tt-flash`를 실행하지 마세요.**
   - 반드시 `ces_serve.sh stop <vision-pilot|auto-e2e|all>` 및 CARLA `SIGTERM`을 사용합니다.
2. **단일 칩 장애 시 Failover 전환**:
   - VisionPilot (Chip 0 → Chip 2): `ces_serve.sh stop vision-pilot && ces_serve.sh start vision-pilot --chip 2 --wait`
   - AutoE2E (Chip 1 → Chip 3): `ces_serve.sh stop auto-e2e && ces_serve.sh start auto-e2e --chip 3 --wait`
3. **RViz OpenGL 이상 시**: `--gl software`로 즉시 `llvmpipe` 소프트웨어 GL 폴백 실행.
