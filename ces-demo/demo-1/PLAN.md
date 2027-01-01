# QuietBox2 CES Demo 실행 계획 및 검증 현황 (PLAN)

> **목표**: Tenstorrent QuietBox2 (`p300c` × 2 = Blackhole 4칩, NVIDIA GPU 없음) 한 대에서 **Autoware (ROS 2 Humble) + 단일 네이티브 RViz2 좌/우 분할 실시간 멀티모델 데모** — Phase 1 (KITScenes Multimodal) 및 Phase 2 (On-Box CARLA 1.0 Closed-Loop + `tt-raster`) — 를 전시 부스 12시간 무중단 수준으로 완성한다.

---

## 1. 범위 분리 원칙

- **포함 (`ces-demo/` 전용)**:
  - **Board 0 (Chip 0 & 1)**: VisionPilot 3-in-1 (`changh95/vision_pilot-p150@2c4e3c3`, `:20000`) + AutoE2E Reactive v1.0 (`changh95/auto_e2e-p150@b272532`, `:20001`) 동시 서빙 (`ces_serve.sh`)
  - **Board 1 (Chip 2 & 3)**: CARLA 1.0 (UE 5.8 Forward-Shading Shipping) + `tt-raster` + Mesa 26.3.0 (`lavapipe` UE 5.8 패치) On-Box 헤드리스 렌더링
  - Phase 1 KITScenes Multimodal val 장면(`ba826f49`, `d96782f8`) 동기 리플레이 + Phase 2 CARLA 1.0 `Town05_Opt` / `Town04_Opt` Dual-Ego 클로즈드루프
  - `2560×1440` (`1920×1080` 폴백) 단일 네이티브 RViz2 통합 화면, 오프라인 MP4 녹화, Tailscale 실시간 브라우저 MJPEG 스트리밍, Clean-State QB2 설치 자동화(`setup_qb2.sh`, `SETUP_QB2.md`, `patches/`)
- **제외 (기존 레거시 유지, 수정 금지)**:
  - Phase 0–5 TensorRT 백엔드 교체 패치(`overlay/`, `config/autoware_tt.ini`, `scripts/tt/ttserve.sh` 등)

---

## 2. Phase 1 마일스톤 및 검증 현황 (Chip 0 & Chip 1 — KITScenes)

### M0. CES 데모 독립 코드·설정·테스트 완성
- [x] `ces_config.py check` 통과 (40자 HF SHA, 이미지 다이제스트, 칩/포트 충돌 없음)
- [x] `test_ces_demo.py` 19/19 통과 (칩-프리)
- [x] `bash -n` 및 `--dry-run` 정상 동작, `ces-demo/` 외부 레거시 파일 수정 0건

### M1. QuietBox2 `p300c` × 2 멀티칩 격리 및 디스패치 검증
- [x] `visible_devices` 모드(`/dev/tenstorrent/<N>:/dev/tenstorrent/<N>` + `TT_METAL_VISIBLE_DEVICES=0`)로 `--ipc host` UMD `/dev/shm` 충돌 완전 해소
- [x] Board 0 **Chip 0 (`:20000`, VP ~8.4 ms / 120 FPS)** + **Chip 1 (`:20001`, AE ~490 ms / 2.04 FPS)** 동시 `eth` 디스패치 (`12×10`) 장기 무중단 서빙 확인 (6일+ 연속 가동)
- [x] `ces_serve.sh smoke all` 양쪽 PASS

### M2. KITScenes Multimodal 데이터셋 준비 및 동기화 검증
- [x] `ba826f49`(프랑크푸르트 간선도로) 및 `d96782f8`(프랑크푸르트 교차로 회전) 54° 가상 전방 카메라 10 Hz + AutoE2E v3.5 6카메라/`map_context`/`route_mask` RQ 캘리브레이션 번들 구축 (`prepare_kitscenes.py`)

### M3. 단일 네이티브 Autoware RViz2 (`2560×1440`) 및 AMD iGPU 검증
- [x] 단일 창 `ces_unified.rviz` (4개 분리 OS 프로세스) + AMD Radeon iGPU OpenGL 4.6 (`radeonsi_dri`) 및 `--gl software` (`llvmpipe`) 폴백 검증
- [x] 12시간 부스 모드(`--booth` = `--x11 --loop --watchdog` + 절전 방지) 및 오프라인 MP4 녹화 검증

### M4. Clean-State QB2 재현 자동화 및 문서화
- [x] `ces-demo/demo-1/scripts/setup_qb2.sh` (`--check`, `--phase1`, `--phase2`, `--phase2-fwd`, `--all`, `--dry-run`), `ces-demo/demo-1/patches/` 3종, `ces-demo/demo-1/SETUP_QB2.md` 완성

### M5. 전시 부스 법무/라이선스 최종 확인 *(오너 진행)*
- [ ] **KITScenes Multimodal** (CC BY-NC 4.0 + `kitscenes.com` 표기) 및 **AutoE2E 체크포인트** (`kitscenes-epoch-5`, CC BY-NC-SA 4.0)의 상업 전시 부스 사용 법무 검토 서명 확보 (Phase 2 CARLA 1.0은 MIT 라이선스 시뮬레이터를 사용하여 데이터셋 의존성 제거)

---

## 3. Phase 2 마일스톤 및 검증 현황 (All 4 Chips — CARLA 1.0 Closed-Loop + `tt-raster`)

### P2-M1. `tt-metal` + `tt-raster` + Mesa 26.3.0 (`lavapipe` UE 5.8) on Board 1 (Chip 2 & 3)
- [x] `tt-metal@3973f4fbb0c` Release (`clang-20`), `tt-raster@f76a123` + `tt-raster-ue58-blackhole.patch` (BC1–BC7 디코드 캐시, 256 텍스처, `R11G11B10F`, `TTR_ALLOW_ZPREPASS`), `mesa-26.3.0` + `mesa-26.3.0-lavapipe-ue58-ttraster.patch` (UE 5.8 Bindless 메모리 타입 `0x07/0x06/0x0F`, `TTR_VK_DEVICE_TYPE=discrete`) 빌드 및 Chip 2 & 3 완전 격리 검증

### P2-M2. CARLA 1.0 Forward-Shading Shipping 쿠킹 (`Town04_Opt`, `Town05_Opt`)
- [x] `carla-1.0-forward-shading-ttraster.patch` (`r.ForwardShading=1`, Nanite/Lumen/VSM/RT 비활성화) 적용 후 `Town04_Opt` + `Town05_Opt` (도심 고층빌딩 + 6차선 고가 순환고속도로) Shipping 패키징
- [x] 고속 UE4 차량 3종(`ford.mustang`, `audi.tt`, `chevrolet.impala`) 선별, 비건물 레이어 언로드(`Buildings` 유지), 단일 `world.get_snapshot()`으로 **~5.0–5.9 FPS 라이브** 달성

### P2-M3. Dual-Ego 클로즈드루프 제어, 실시간 3D 정합 및 60대 트래픽
- [x] OpenDRIVE 1.4 래스터화(`carla_xodr_rasterizer.py`, `~1.5 ms/tick`, upstream AutoE2E 14-ch/2-ch 의미 정합)
- [x] VisionPilot 임계 감쇠 Pure-Pursuit + 카메라 헤딩 제어(`±5.5° → ±0.2°`, 평균 오차 `0.03–0.09 m`) 및 `steering_wheel_deg` 게이지 수정
- [x] AutoE2E 매 틱 HD Semantic Map 갱신 + `refine_autoe2e_trajectory_realtime()` + CARLA 3D `road_z_profile` 투영(커브·고가 램프 픽셀 정합)
- [x] 60대 14색 다차선 트래픽 + 15틱 타이트 버블 리사이클러 + 360° 구름 스카이돔 + Tailscale `/live` MJPEG 브라우저 스트리밍(`live_stream_node.py`, `serve_tailscale.py`)
- [x] 전체 단위 테스트 (`test_ces_demo.py` + `test_phase2_carla.py`) 통과 및 60초 녹화 영상 GitHub Release(`phase2-carla1-fwd-videos`) 게시

---

## 4. 핵심 리스크 및 운영 완화 전략

| 리스크 | 상태 | 완화 및 대응 전략 |
| --- | :---: | --- |
| **`p300c` 4칩 간섭 / UMD 뮤텍스 충돌** | **해결됨** | Board 0 (`Chip 0/1`)은 단일 `/dev/tenstorrent/<N>` 매핑 + per-chip `flock`; Board 1 (`Chip 2/3`)은 `TT_VISIBLE_DEVICES=2,3` + `~/.config/tt-raster/host.env` + `TTR_DISPATCH_CORE=worker` |
| **라이선스 제약 (Phase 1 KITScenes & AutoE2E 체크포인트)** | **법무 확인 필요** | 화면/영상 출처 표기(`kitscenes.com`) 유지; 상업 전시 승인 전 Phase 2 CARLA 1.0(MIT) + VisionPilot(Apache-2.0) 조합 즉시 운용 가능 |
| **AMD iGPU `/dev/dri` 호환성** | **해결됨** | `--gl auto` 자동 프로브 + `--gl software` (`llvmpipe`) 즉시 폴백 |
| **장시간 부스 운전 안정성** | **해결됨** | 단일 in-flight 요청 큐, 자동 재연결 HUD, `--watchdog`, 15틱 NPC 리사이클러, 강제 종료(`kill -9`/`tt-smi -r`) 금지 수칙 |
