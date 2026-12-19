# QuietBox2 CES Demo 실행 계획 (PLAN)

> **목표**: Tenstorrent QuietBox2 (`p300c` × 2 = Blackhole 4칩, NVIDIA GPU 없음)에서 **Autoware (ROS 2 Humble) + RViz 좌/우 분할 실시간 멀티모델 데모**(좌: TIER IV VisionPilot 3-in-1 / 우: AutoE2E Reactive v1.0, 데이터: KITScenes Multimodal)를 전시 부스 8시간 무중단 수준으로 완성한다.

---

## 1. 범위 분리 원칙

- **포함 (`ces-demo/` 전용)**:
  - VisionPilot 3-in-1 (`changh95/vision_pilot-p150@2c4e3c3`) + AutoE2E Reactive v1.0 (`changh95/auto_e2e-p150@b272532`) 동시 서빙
  - QuietBox2 4칩 중 2칩 활성(Chip 0, Chip 2) + 2칩 예비(Chip 1, Chip 3) 멀티칩 오케스트레이션 (`ces_serve.sh`)
  - KITScenes Multimodal val 장면(`ba826f49`, `d96782f8` 기본 + 검증된 12장면) 동기 리플레이 및 ROS 2 Humble 추론 노드
  - `2560×1440` (`1920×1080` 폴백) 좌/우 분할 RViz 레이아웃, 오프라인 MP4 녹화, 부스 Watchdog
- **제외 (기존 레거시 유지, 수정 금지)**:
  - Phase 0–5 TensorRT 백엔드 교체 패치(`overlay/`, `config/autoware_tt.ini`, `scripts/tt/ttserve.sh` 등)
  - Diffusion Planner / CenterPoint / YOLOX / BEVDet / BEVFormer / METEOR 1·2 레거시 데모

---

## 2. 마일스톤 및 합격 기준 (Acceptance Criteria)

### M0. CES 데모 독립 코드·설정·테스트 완성 *(칩/Docker 미접근)*
- **산출물**: `ces_demo.ini`, `ces_config.py`, `ces_serve.sh`, `ces_rviz_lib.py`, `ces_replay_node.py`, `run_ces_demo.sh`, `test_ces_demo.py`, `README.md`, `PLAN.md`
- **합격 기준**:
  - [x] `ces_config.py check` 통과 (40자 HF SHA, 이미지 다이제스트, 칩/포트 충돌 없음)
  - [x] `test_ces_demo.py` 전체 통과 (배어 호스트 Python 3.12 stdlib 환경에서 0 실패)
  - [x] `bash -n` 문법 검사 통과 및 `ces_serve.sh` / `run_ces_demo.sh` `--dry-run` 정상 출력
  - [x] `ces-demo/` 외부 추적 파일 수정 0건

### M1. QuietBox2 `p300c` × 2 멀티칩 격리 및 디스패치 검증 *(Bring-Up 에이전트 연계)*
- **작업**:
  1. `vision_pilot-p150@2c4e3c3` 및 `auto_e2e-p150@b272532` 컨테이너 이미지/가중치 풀 완료 확인
  2. `p300c` 듀얼칩 보드에서 `device_select_mode`(`visible_devices` vs `device_id` vs `all_devices_vis`) 동작 실측 — 특히 **Chip 2(`/dev/tenstorrent/2`)**가 Chip 0과 간섭 없이 단독 오픈되는지 확인
  3. **ETH 디스패치 vs Worker 디스패치** 실측:
     - `p300c`는 보드 내 칩 0↔1, 칩 2↔3 간 이더넷 링크를 가지므로, Chip 0 + Chip 2 동시 오픈 시 `eth` 디스패치(12×10 그리드) 안정성 검증
     - 충돌·행 발생 시 `ces_demo.ini`의 `dispatch = worker` (또는 `--dispatch worker`) 전환 후 레이턴시 재측정
- **합격 기준**:
  - [ ] Board 0 Chip 0(`:20000`)과 Board 1 Chip 2(`:20001`) 동시 기동 및 양쪽 `/health == ok`
  - [ ] `ces_serve.sh smoke all` 양쪽 PASS (VisionPilot 참조 오차 기준 이내, AutoE2E ADE ≤ 0.1 m / FDE ≤ 0.5 m)
  - [ ] `ces_serve.sh stop all` 후 칩 락 해제, `fuser` 비어 있음, `journalctl -k`에 `tenstorrent` 오류 없음

### M2. KITScenes Multimodal 데이터셋 준비 및 동기화 검증
- **작업**:
  1. 우선 장면 `ba826f49`(프랑크푸르트 간선도로, 370프레임)와 `d96782f8`(프랑크푸르트 교차로 회전 2회, 430프레임)의 54° 가상 전방 카메라 10 Hz 프레임 추출 + AutoE2E 6카메라/`map_context`/`route_mask` 스텝 번들 구성
  2. 선택적으로 검증된 12개 val 장면 전체로 확장
- **합격 기준**:
  - [ ] `frames.json` + 전방 1920×1080 JPEG + 6카메라 + `autoe2e_steps/step_*.npz` 로드 성공
  - [ ] 10 Hz VisionPilot 입력과 2 Hz AutoE2E 입력의 타임스탬프·자차 포즈 오차 0 ms (동일 `ces_scene_player` 기준)

### M3. Autoware + 좌/우 분할 RViz (`2560×1440`) 렌더링 및 AMD iGPU 검증
- **작업**:
  1. QuietBox2 `HDMI-1` `2560×1440` (Wayland + XWayland `DISPLAY=:0`)에서 좌/우 2개 RViz2 창 타일링 검증
  2. AMD Radeon iGPU `/dev/dri` 하드웨어 OpenGL 프로브 vs `llvmpipe` 소프트웨어 GL 성능·안정성 비교
  3. `--synthetic` 선행 검증 → 실제 KITScenes 장면 실시간 1.0× 리플레이 검증 → `--record` MP4 녹화본 육안 검수
- **합격 기준**:
  - [ ] 좌/우 RViz 창이 겹침 없이 `1280×1440` + `1280×1440` 정렬, 30 Hz 부드러운 자차 추적
  - [ ] VisionPilot 10 Hz 실시간(스킵 0, 호출 ≤ 20 ms), AutoE2E 2 Hz 실시간(호출 ≤ 550 ms, 스킵 ≤ 2%)
  - [ ] 좌측 2 m 녹색 코리더 + L1/L2/L3 CIPO + 조향 다이얼, 우측 0–5 s 실선 + 5–6.4 s 반투명 궤적 + Lanelet2 HD 맵 + 6카메라 모자이크 정상 표시

### M4. 8시간 부스 연속 운전(Soak) 및 장애 복구 리허설
- **작업**:
  1. `--x11 --loop --watchdog` 모드로 **8시간 연속 소크 테스트** 실행
  2. 주기적 메모리/디스크/컨테이너 로그 크기 점검 및 `vp_frames.jsonl` / `ae_frames.jsonl` 레이턴시 드리프트 분석
  3. 의도적 단일 노드 재시작 & Failover 칩(Chip 0 → Chip 1, Chip 2 → Chip 3) 전환 리허설
- **합격 기준**:
  - [ ] 8시간 동안 서버 OOM·칩 행·무응답 0건
  - [ ] Failover 칩 전환 후 데모 화면 정상 복구 시간 ≤ 120초 (웜 JIT 캐시 기준)

### M5. 전시 부스 법무/라이선스 최종 확인
- **작업**: 아래 3절 라이선스 리스크에 대한 법무/전시 오너 서명 확보

---

## 3. 핵심 리스크 및 완화 전략

| 리스크 | 영향도 | 발생 가능성 | 완화 및 대응 전략 |
| --- | :---: | :---: | --- |
| **`p300c` 멀티칩 격리 이슈** (`tt_kernel_manifest.json`의 `TT_METAL_VISIBLE_DEVICES=0` 고정값과 칩 ID > 0 매핑 불일치) | 높음 | 중 | `ces_serve.sh`는 `tt-model serve`에 의존하지 않는 `docker` 런처를 기본 제공하며, `device_select_mode` 3종(`visible_devices`, `device_id`, `all_devices_vis`)을 설정 한 줄로 전환 가능. Bring-up 단계에서 Chip 2 단독 테스트로 즉시 확정 |
| **ETH 디스패치 충돌** (`p300c` 듀얼칩 보드에서 ETH 코어가 보드 내 링크로 사용 중일 가능성) | 높음 | 중 | 1차로 물리 보드 분리(Chip 0 on Board 0, Chip 2 on Board 1) 적용. `eth` 오픈 실패/불안정 시 `ces_serve.sh --dispatch worker` (및 AutoE2E `--num-cqs 1`)로 즉시 폴백 (그리드 11×10, 소폭 속도 저하 외 동일 정확도) |
| **라이선스 제약 (중요!)** — **KITScenes Multimodal**: CC BY-NC 4.0 + `kitscenes.com` 링크 필수 / **AutoE2E 체크포인트**: CC BY-NC-SA 4.0 (비상업) / VisionPilot: Apache-2.0 | **매우 높음** | 확정 | **CES 상업 전시 부스 사용 전 반드시 법무 검토 필요.** (1) KIT-MRT 및 Autoware Foundation과 전시/연구 시연 허가 확인, (2) 모든 화면·영상·배너에 `https://kitscenes.com` 및 원저작자 명시, (3) 법무 미승인 시 즉시 전환 가능한 대체 수단(Apache-2.0 VisionPilot 단독 또는 사내/CC BY 4.0 데이터셋 리플레이) 준비 |
| **AMD Radeon iGPU `/dev/dri` 호환성** (호스트 커널 7.0 AMDGPU vs Ubuntu 22.04 Autoware 컨테이너 Mesa 버전 차이) | 중 | 중 | `run_ces_demo.sh --gl auto`가 컨테이너 내부에서 `glxinfo -B`로 RadeonSI DRI를 자동 프로브하고 실패 시 즉시 `LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=8` (`llvmpipe`)로 폴백. Lexus ego 메쉬를 ~18k 삼각형으로 경량화하여 소프트웨어 GL에서도 부드럽게 유지 |
| **Wayland + XWayland 창 배치 차이** (일부 Wayland 컴포지터가 Qt `Window Geometry` X/Y 좌표를 무시) | 중 | 중 | RViz YAML `Window Geometry` 설정에 더해, 부스 X11/XWayland 세션에서 GNOME 타일링 단축키(`Super+Left`/`Super+Right`) 또는 `wmctrl`/`xdotool` 위치 고정 확인 (M3 체크리스트) |
| **8시간 부스 연속 운전 중 메모리 누수 / 칩 정지** | 높음 | 중 | (1) `ces_replay_node.py`는 단일 in-flight 요청 + 최신 프레임 큐로 지연 누적 원천 차단, (2) 서버 일시 오류 시 노드 종료 대신 HUD `RECONNECTING` 표시 후 자동 재연결, (3) `--watchdog`으로 `/health` 및 노드 감시, (4) 강제 종료(`kill -9`/`tt-smi -r`) 전면 금지, (5) Chip 1 & Chip 3 예비 칩 즉시 전환 절차 문서화 |

---

## 4. Bring-Up 에이전트 인계(Integration Handoff) 확인 항목

병렬 Bring-Up 에이전트가 QuietBox2에서 아래 항목을 완료·공유하면 즉시 M1–M3 실행으로 연결합니다:

1. **Docker 이미지 및 HF 캐시 위치**:
   - `tt-model/vision_pilot-p150:99a4c4665281`, `tt-model/auto_e2e-p150:1b0867ec22d4`, `ghcr.io/autowarefoundation/autoware:universe-devel-cuda-humble-2.0.0` 로드 여부
   - 가중치/JIT 캐시 경로 (`~/.cache/tt-model`, `~/.cache/huggingface`) 확인
2. **`p300c` 멀티칩 실측 결과**:
   - Chip 0 + Chip 2 동시 실행 시 확정된 `device_select_mode` (`visible_devices` | `device_id` | `all_devices_vis`)
   - `eth` vs `worker` 디스패치 및 `AUTOE2E_NUM_CQS` (`2` vs `1`) 확정값
   - 실측 KMD / FW 버전 (`2.9.0` / `19.14.0.0` 변동 시 `ces_demo.ini` `[platform]` 업데이트)
3. **KITScenes 데이터 경로**:
   - `ba826f49`, `d96782f8` 추출 데이터(`frames.json`, 전방 JPEG, AutoE2E 6카메라 및 `map_context`/`route_mask` npz) 저장 경로 → `CES_DATA_DIR` 또는 `--data-dir`에 전달
4. **호스트 시스템 튜닝**:
   - `net.core.rmem_max` 값 (권장 ≥ 5,242,880; 미만일 때도 `cyclonedds_ces.xml`로 정상 기동)
   - XWayland `DISPLAY=:0` / `xhost +local:docker` 권한 및 `/dev/dri` Mesa 동작 여부
