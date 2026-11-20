# Autoware on Tenstorrent — Machine 1 → QB2 실행 플랜

2026-11-20 · Hyunggi Chang

## 목표와 원칙

Machine 1에서 Autoware의 AI 모듈을 하나씩 TT 백엔드로 바꿔 검증하고, 같은 컨테이너와 launch 설정을 그대로 QB2로 옮겨 4칩 데모로 완성한다.

- **데모 메시지:** "Your Autoware, on Tenstorrent" — Autoware를 TT 플랫폼에서 쉽게 쓸 수 있다. 보조 메시지는 "내 모델도 올릴 수 있다".
- **무대:** Autoware 표준 시뮬레이터 두 개. Logging simulator(실데이터 bag 재생, 4칩 모두 가동)와 Planning simulator(closed loop, Diffusion Planner).
- **최종 산출물:** Autoware 노드에 `backend:=tensorrt|tt` 선택지를 더하는 오버레이 패키지(가칭 `autoware_tt`), 칩별 모델 서버 실행 구성, 명령 한 줄로 뜨는 launch.

| 구분 | Machine 1 | Machine 2 (QB2) |
| --- | --- | --- |
| 하드웨어 | RTX 5090 + p150a 1장 | Blackhole 칩 4개 |
| 역할 | 모듈 단위 검증, TensorRT 기준선 비교 | 4칩 통합, 데모 구축, 리허설 |
| TT 모델 동시 실행 | 1개 | 4개 (칩당 1개) |
| GPU 사용 | 기준선과 아직 안 옮긴 모듈에만 | 없음 |

**GPU 규칙**

- TT 백엔드로 도는 구성은 모두 `CUDA_VISIBLE_DEVICES=""` 상태에서 검증한다. 이 조건을 통과한 것만 QB2로 넘긴다.
- 5090의 용도는 두 가지뿐이다. 같은 입력에 대한 TensorRT 출력을 기준선으로 기록하는 것, 그리고 아직 TT로 옮기지 않은 모듈을 임시로 돌리는 하이브리드 구성.
- CARLA는 메인 경로에서 제외하고 선택 사항으로 둔다. 전시장에서 쓸 수 없고 개발 플랫폼 메시지에도 필요 없다.

## Machine 1: 모듈 단위 검증 (Phase 0~5)

Machine 1의 목표는 "모듈 하나를 TT로 바꿔도 Autoware가 똑같이 돈다"를 모듈마다 증명하는 것이다. p150a가 1장이라 한 번에 TT 모델 하나만 올리고, 나머지 모듈은 5090의 TensorRT로 돌리는 하이브리드 구성으로 진행한다.

### Phase 0. 환경 고정

- [x] Autoware 버전을 포팅 패키지들이 기준으로 삼은 autoware_universe 커밋(`9ceaccf`)에 맞춘다. 전처리·후처리가 이 커밋 기준으로 포팅되어 있다.
- [x] tt-metal을 패키지들이 쓰는 커밋(`44d6650`)과 각 모델의 `patches/`로 고정하고, `tt` / `tt-model` CLI를 설치한다. (이미지에 내장된 44d6650과 패치 2개로 고정했다. 호스트 빌드는 하지 않았다.)
- [x] Autoware를 CUDA 포함으로 빌드한다. TensorRT 기준선용이다. (사전 빌드된 CUDA 이미지 + 55개 패키지 오버레이)
- [ ] 데이터 준비: Autoware 샘플 맵(Planning simulator용), Autoware 샘플 rosbag, PandaSet 일부를 ROS 2 bag으로 변환(카메라 6대 + LiDAR, CC BY 4.0).
  - 진행: 샘플 맵·rosbag·ML 모델 5종과 PandaSet 2개 시퀀스(019, 090) 원본 추출·검증은 끝났다. ROS 2 bag 변환은 Phase 3의 변환기 작업으로 넘긴다(계약은 `docs/phase0/data.md` 6장).

종료 조건: 5090에서 기본 TensorRT 구성으로 두 시뮬레이터가 돌고, p150a에서 Diffusion Planner와 CenterPoint 서버가 각각 샘플 요청에 응답한다.

### Phase 1. 백엔드 교체 패턴 정의 (Diffusion Planner로 레퍼런스 구현)

- [ ] `autoware_diffusion_planner` 노드에 `backend` 파라미터를 추가한다. `tt`일 때는 TensorRT 추론 대신 p150a 서버로 15개 입력 텐서를 보낸다. 텐서 생성(`create_input_data()`)은 노드 것을 그대로 쓴다.
- [ ] 후처리 중복을 정리한다. TT 서버는 속도 스무딩과 force stop 같은 노드의 후처리까지 수행하므로, 노드 쪽 후처리를 건너뛸지 서버에서 원시 출력을 받을지 하나로 정한다. 방향지시등 유지 시간처럼 서버가 상태를 갖지 않는 부분은 노드에 남긴다.
- [ ] 공용 클라이언트 라이브러리를 만든다: 타임아웃, 헬스 체크, 서버가 죽었을 때의 동작. 이후 모든 모듈이 이걸 재사용한다.

종료 조건: `CUDA_VISIBLE_DEVICES=""`로 노드가 빌드·실행되고, TensorRT 대비 바뀐 코드 줄 수를 기록한다. 이 diff가 부스 화면의 재료가 된다.

### Phase 2. Planning simulator closed loop (Diffusion Planner)

- [ ] 같은 맵과 같은 경로 세트를 `backend:=tensorrt`와 `backend:=tt`로 각각 달려 궤적을 비교한다. 모델 카드는 fp32 CPU 레퍼런스와만 비교했으므로, TensorRT 대비 비교는 이 단계에서 새로 채운다.
- [ ] 서버 왕복을 포함한 계획 1회 지연을 측정하고 10Hz 주기 안에 드는지 확인한다.
- [ ] dummy 차량·보행자를 넣은 시나리오 몇 개로 정지·회피 동작을 확인한다.

종료 조건: GPU를 가린 상태로 정한 목적지들을 완주하고 계획 주기를 유지한다.

### Phase 3. Perception 모듈 단위 검증 (Logging simulator, 하이브리드)

- [ ] 검증 대상 모듈 하나만 TT로, 나머지는 TensorRT로 돌린다.
- [ ] 순서: CenterPoint(Autoware 기존 파라미터 `lidar_detection_model`로 base/tiny 전환) → 카메라·퓨전 3D 검출(BEVFormer 등, PandaSet bag) → YOLOX.
- [ ] 모듈마다 같은 bag에서 TensorRT 출력과 객체 매칭률을 비교하고, 토픽·메시지 형식이 동일한지, 주기가 유지되는지 확인한다.
- [ ] CenterPoint base는 호스트 전처리·후처리 때문에 Python 호출 기준 약 173ms라, tiny로 갈지 호스트 최적화를 할지 이 단계에서 정한다.
- [ ] localization을 돌리지 않으므로, bag에 기록된 pose를 Autoware 자차 위치로 쓰는 방법을 확정한다.

종료 조건: 모듈별 TT 대 TensorRT 비교표가 있고, 각 모듈이 GPU 없이 동작한다.

### Phase 4. 패키징 (`autoware_tt`)

- [ ] 오버레이 패키지와 launch 설정으로 백엔드 선택을 정리한다.
- [ ] 모델 서버 실행 구성(docker compose 등)을 만들되, 처음부터 모델마다 칩 번호를 지정할 수 있게 한다. QB2의 칩 배치를 대비한 것이다.
- [ ] 가중치와 JIT 커널 캐시를 미리 받아두는 스크립트를 만든다. CenterPoint 기준 첫 로드 컴파일이 약 74초라, 전시장에서는 캐시가 반드시 데워져 있어야 한다.
- [ ] 새 머신에서 설치부터 실행까지 되는 README를 쓴다.

종료 조건: 깨끗한 환경에서 README만 보고 실행되고, 백엔드 전환 diff가 데모 화면용으로 정리되어 있다.

### Phase 5. Machine 1 리허설

- [ ] 모듈을 돌아가며 TT로 바꾸는 순환 리허설을 한다.
- [ ] 모델 교체 절차(서버 재시작, 노드 재시작)에 걸리는 시간을 잰다. QB2의 "한 칩만 교체" 장면의 기준이 된다.
- [ ] 데모 대시보드 초안(칩 배치도, 모듈별 지연)을 만든다.

종료 조건: 아래 QB2 단계로 넘어갈 준비가 끝난다.

## Machine 2 (QB2): 4칩 통합과 데모 (Phase 6~9)

QB2에서는 새로 만드는 것 없이, Machine 1의 컨테이너와 launch 설정에서 칩 배치만 바꿔 4개 모델을 동시에 올린다. 가장 먼저 칩별 독립 실행부터 확인한다.

### Phase 6. QB2 bring-up

- [ ] 최우선: 프로세스 4개가 칩을 하나씩 따로 여는지 확인한다. 포팅 패키지들은 디스패치를 칩의 이더넷 코어로 옮기는 패치를 쓰는데, 칩끼리 이더넷으로 연결된 QB2에서도 문제없는지 검증해야 한다.
- [ ] 칩 번호 매핑을 확정하고 모델 서버 4개를 동시에 띄운다.
- [ ] 4개에 동시에 부하를 걸었을 때 각 모델의 지연이 단독 실행 대비 유지되는지 잰다. "칩끼리 간섭 없음"을 부스에서 말하려면 이 숫자가 있어야 한다.
- [ ] 호스트 CPU 여유를 잰다. 모델들의 전처리·후처리와 Autoware 스택 전체가 같은 호스트 CPU를 나눠 쓰기 때문에, 칩보다 호스트가 먼저 병목이 될 수 있다.

종료 조건: 4개 모델이 동시에 서빙되고, 단독 대비 동시 실행 지연이 기록되어 있다.

### Phase 7. 스택 이전

- [ ] Machine 1의 구성을 그대로 가져와 칩 배치만 바꾼다. 기본 배치는 아래와 같다.
- [ ] Logging simulator에서 칩 4개가 모두 일하는지 확인한다. TIER IV 데이터가 오기 전에는 PandaSet과 샘플 bag으로 진행한다.
- [ ] Planning simulator closed loop를 다시 확인한다.

| 칩 | 모듈 | 교체 후보 |
| --- | --- | --- |
| 0 | LiDAR 3D 검출: CenterPoint | base, tiny |
| 1 | 카메라·퓨전 3D 검출: BEVFormer | StreamPETR, BEVDet, TransFusion, PointPainting |
| 2 | 2D 인지: YOLOX | SceneSeg, FRNet |
| 3 | 계획: Diffusion Planner | 고정 |

종료 조건: GPU 없는 QB2에서 두 시뮬레이터가 모두 돈다.

### Phase 8. 데모 구축

- [ ] 부스의 네 장면을 만든다: 표준 실행 명령, 백엔드 전환 diff, Autoware 파라미터로 한 칩의 모델만 교체(나머지 세 칩은 계속 동작), Hugging Face 컬렉션 QR 코드.
- [ ] 칩 배치도와 모듈별 지연을 보여주는 대시보드를 완성한다.
- [ ] 자동 반복 루프와 watchdog을 넣고, 스택이 죽으면 녹화 영상으로 넘어가게 한다.
- [ ] TIER IV 실데이터 bag을 적용한다.

종료 조건: 아무도 만지지 않아도 데모가 반복되고, 교체 장면을 관람객 앞에서 반복해도 깨지지 않는다.

### Phase 9. 리허설

- [ ] 8시간 연속 구동 테스트를 한다.
- [ ] 전원을 껐다 켰을 때 자동으로 데모 상태까지 복구되는지 확인한다.
- [ ] 네트워크 없이 도는지 확인한다. 가중치와 JIT 캐시가 모두 로컬에 있어야 한다.
- [ ] 모델 교체 장면을 수십 번 반복해 실패율을 확인한다.

종료 조건: 전시장에 그대로 들고 갈 수 있는 상태.

## 주요 리스크와 대응

가장 큰 리스크는 QB2에서 칩 4개를 독립적으로 쓸 수 있는지이고, 이건 장비를 받은 첫날 확인한다.

| 리스크 | 영향 | 확인 시점 | 대응 |
| --- | --- | --- | --- |
| 이더넷 코어 디스패치 패치가 QB2에서 충돌 | 4칩 동시 실행 불가 | Phase 6 첫날 | 패키지에 있는 `dispatch="worker"` 모드로 전환(컴퓨트 그리드가 조금 줄고 약간 느려짐) |
| 호스트 CPU 병목 | 모듈 주기 미달 | Phase 6 | CenterPoint tiny 사용, 호스트 전처리 최적화, 데모에 불필요한 Autoware 노드 제외 |
| TIER IV 데이터 지연 또는 센서 구성 불일치 | 카메라 칩 장면이 빈약해짐 | 데이터 요청 시점 | 카메라 3D 모델은 nuScenes식 6카메라 구성 기준이라 요청 시 센서 구성부터 확인, 안 맞으면 PandaSet으로 대체 |
| 학습 데이터 라이선스 | 회사 부스 사용 불가 가능성 | 전시 전 법무 검토 | CenterPoint는 nuScenes·Argoverse 2, BEVFormer는 nuScenes로 학습되어 상업 사용 전 확인 필요. Diffusion Planner는 TIER IV 데이터로 학습되어 해당 없음. 모델 카드의 nuScenes 데모 영상은 부스에 쓰지 않음 |
| Diffusion Planner 후처리 중복 | 궤적이 TensorRT와 달라짐 | Phase 1 | 노드와 서버 중 한쪽에서만 후처리 수행 |
| 모델 교체 시 노드·서버 재시작 필요 | 교체 장면이 끊겨 보임 | Phase 5 | 캐시가 데워진 상태의 로드 시간(CenterPoint 약 7초)을 기준으로 장면을 설계하고, 화면에 교체 진행 상태를 표시 |
| Autoware 버전 불일치 | 메시지·전처리가 어긋남 | Phase 0 | 포팅 기준 커밋으로 고정 |

## 열린 결정 사항

- [ ] 전시 날짜와 장소. 정해지면 Phase별 일정을 역산한다.
- [ ] TIER IV 데이터 요청 범위: 센서 구성(LiDAR 종류, 카메라 수와 배치), bag 길이, 전시 화면 사용 허락.
- [ ] 노드와 모델의 연결 방식: HTTP 서버 호출 또는 프로세스 내 Python/C++ API. Diffusion Planner 기준 HTTP 서빙은 약 37ms, Python 호출은 약 27ms라 약 10ms 차이가 난다.
- [ ] 칩 1에 올릴 카메라·퓨전 모델 선택.
- [ ] `autoware_tt` 오버레이 패키지의 공개 여부와 Autoware 업스트림 기여 여부.
- [ ] 학습 데이터 라이선스에 대한 법무 검토 결과.

## Phase 0 정찰 결과와 플랜 정정 (2026-11-20)

Phase 0 착수 전에 Machine 1에서 읽기 전용 정찰을 했고, 핵심 주장은 별도의 검증 패스로 다시 확인했다. 근거와 출처는 `docs/phase0/recon-findings.md`에 있다. 위 본문은 그대로 두고, 달라진 점만 여기에 적는다.

**확인된 것**

- tt-metal 핀 `44d6650`은 실제로 `44d66500520fda9f2c7060c0f6b41ec48f7ab37e`(2026-10-06)이고, 세 패키지(Diffusion Planner, CenterPoint, BEVFormer)가 같은 커밋과 같은 패치 2개를 쓴다. 빌드 하나로 세 모델을 모두 서빙할 수 있다.
- autoware_universe `9ceaccf`와 HF 레포 3개는 존재하고 공개되어 있다. p150a의 펌웨어(착수 시점 19.12.0.0)와 KMD(2.11.0)는 문서상 최소 요구를 충족했다. 이후 사용자가 `tt update`로 펌웨어를 19.15.0.0으로 올렸고, 고정한 TT 이미지는 회귀 없이 그대로 돈다(`docs/phase0/tt-stack-update.md`).

**정정된 것**

- `9ceaccf`는 릴리스가 아니라 main 브랜치 커밋이다. 이 커밋을 고정한 `autoware.repos`는 없으므로, `autoware.repos@2.0.0`에서 universe를 `9ceaccf`로, autoware_launch를 `f838542`로 바꾼 커스텀 매니페스트를 쓴다(`scripts/autoware/phase0.repos`). autoware_core 1.10.0은 이미지에 내장된 것을 그대로 쓴다.
- Autoware는 공식 Dockerfile을 다시 빌드하지 않고, 사전 빌드된 `universe-devel-cuda-humble-2.0.0` 이미지(CUDA 12.8.2, TensorRT 10.8)에 오버레이를 빌드한다. 5090(sm_120)에서 TensorRT 10.8이 Diffusion Planner의 `IPluginV3` 플러그인을 정상 빌드하는지가 Phase 0의 가장 큰 불확실성이었다(해소됨, 아래 "Phase 0 실행 결과" 참고).
- 컨테이너 런타임은 이 머신의 rootless Docker 28.5.2를 쓴다. 기본 `docker`는 podman 3.4.4 래퍼라서 CDI도 안 되고 `tt-model`도 거부한다. `tt-model`은 PyPI가 아니라 git 커밋 `0ca9e40`으로 설치한다. `tt update`는 sudo와 펌웨어 갱신을 하므로 에이전트가 실행하지 않았고, 사용자가 직접 실행했다(2026-11-20).
- TT 서버는 HF 레포의 사전 빌드 이미지를 `tt-model`로 띄운다. 호스트 tt-metal 빌드는 Phase 0의 필수 경로가 아니다.
- Phase 0 종료 조건 보정: 스톡 Planning simulator는 TensorRT를 쓰지 않는다(dummy perception과 rule-based planner). TensorRT가 도는 것은 `planning_setting:=diffusion_planner`일 때뿐이므로, 스톡 Planning, Diffusion Planner(TensorRT) Planning, CenterPoint(TensorRT) Logging의 세 구성을 확인한다.
- 수치 보정: CenterPoint 173ms, 콜드 74초, 웜 7초는 모델 카드 초판 값이다. 현재 카드는 29.8ms(샘플), 44.5ms(2-sweep 프레임), 콜드 58.4초, 웜 12.8초다. Diffusion Planner는 콜드 352~358초, 웜 13~21초다. 따라서 Phase 3의 "tiny로 갈지 호스트 최적화를 할지" 결정은 사실상 필요 없고, Phase 5의 모델 교체 장면은 모델당 13~21초를 기준으로 설계한다. 이 값은 저자의 8 vCPU 호스트에서 잰 것이라 이 머신에서 다시 잰다.
- Phase 1: 노드에는 `model.backend`(`tensorrt`, `ort_cpu`, `ort_cuda`, `ort_tensorrt`)가 이미 있으므로 새 파라미터가 아니라 `tt` 값과 구현을 추가하는 작업이다. 또 TT 서버는 정규화 전의 원시 텐서를 받아 스스로 정규화하는데, 노드는 `create_input_data()` 직후에 정규화하므로 그대로 보내면 이중 정규화가 된다. 서버의 후처리(속도 스무딩, force stop, 방향지시등)와 노드의 후처리 중복 문제는 `params.stopping_threshold=0`과 `output_format=npz`로 원시에 가까운 출력을 받아 노드의 후처리를 한 번만 돌리는 방향이 유력하다.
- HTTP 37ms와 Python 27ms의 차이는 대부분 서버측 base64/npz 디코딩(8.4~8.6ms)이다. 서버에 raw 텐서 경로를 추가하면 대부분 줄일 수 있고, 서버 코드는 우리 쪽 패키지다. 다만 C++ 클라이언트는 NPZ를 직접 써야 한다.
- BEVFormer는 TensorRT 내보내기 그래프를 재구현한 포팅이고 nuScenes 리그 전용이며(6 x 1080p에 호스트 기준 약 190ms), `autoware_launch`에는 연결되어 있지 않다. 카메라 모듈은 별도 launch와 PandaSet에서 BEVFormer 입력 규약으로 바꾸는 변환기가 필요하다(Phase 3). `lidar_detection_model`은 `centerpoint` 또는 `centerpoint/centerpoint_tiny`로 CLI에서 바로 바뀌지만, TT 서버는 프로세스당 변형 하나라 전환하려면 서버를 재시작해야 한다.
- 샘플 rosbag에는 이미지가 없고 VelodyneScan 원시 패킷만 있어 CenterPoint 전용이다. 자차 pose는 선택이 아니라 필수이고(CenterPoint 누적과 tracker가 TF `map->base_link`를 쓴다), PandaSet bag에는 pose, `/clock`, TF를 변환 단계에서 넣어야 한다.
- PandaSet은 공식 배포처가 사라졌고(검증된 경로는 제3자 HF 미러 `georghess/pandaset` 하나), 라이선스는 CC BY 4.0과 Dataset Terms가 함께 적용되며, 데이터가 pickle이라 Phase 0에서는 필요한 시퀀스만 범위 추출하고 스캔만 한다. 이 미러와 샘플 rosbag의 라이선스를 법무 검토 목록에 추가한다.
- p150a는 다른 실험들과 공유한다. 그 실험들이 쓰는 락 파일(`$TTAW_CHIP_LOCK`)에 `flock`을 걸고 서버 수명 전체 동안 유지해야 하며(`tt-model`은 이 락을 모른다), 서버는 SIGTERM으로만 종료한다(비정상 종료 시 `tt-model`이 장치 리셋을 실행한다).
- QB2 첫날 확인 항목 추가: 패키지는 p150 한 장에서만 검증되었고 ETH 디스패치와 12x10 그리드를 전제한다. 칩 번호 선택(`serve-default.sh`의 `TT_METAL_VISIBLE_DEVICES=0` 고정 대 앱의 `TT_DEVICE_ID`)을 확인하고, `dispatch=worker`는 `tt-model serve`로 넘길 수 없어 수동 `docker run`이 필요하며, QB2 보드 구성(p300 여부)을 확인한다.

**사용자 결정이 필요한 것 (모두 sudo 또는 계정이 필요해서 하지 않았음)**

- 커널 업데이트 고정(또는 업데이트 때마다 `tenstorrent` DKMS 재확인), 오래된 DKMS 2.5.0 항목 정리.
- 지연 측정용 CPU governor를 `performance`로 변경.
- `gh` 토큰의 tenstorrent 조직 SAML 재승인(현재는 익명 `curl`/`git` 사용).
- 호스트 `net.core.rmem_max`(현재 212992)를 올리는 것(`sudo sysctl -w net.core.rmem_max=2147483647`, 재부팅하면 원복). 이미지의 기본 CycloneDDS 설정이 5 MB 이상을 요구해서 이 머신에서는 우리가 만든 완화 설정을 쓰고 있다. 정찰 때는 "한 컨테이너 안에서 돌리니 불필요"라고 적었지만 틀렸다. 로깅 시뮬레이터의 상단 라이다 플레이크(아래 Phase 0 실행 결과)가 이 버퍼 크기와 관련 있는지 가려내는 가장 싼 실험이기도 하다. (결과: 이 플레이크의 원인으로 확인됨. 아래 Phase 0 실행 결과 참조.)

진행 상황과 측정 결과는 `docs/phase0/`에 쌓는다.

## Phase 0 실행 결과 (2026-11-21)

자세한 근거와 측정값은 `docs/phase0/README.md`와 트랙별 문서(`tt.md`, `autoware.md`, `data.md`)에 있다. 트랙마다 독립 검증을 거쳤고, 검증에서 나온 스크립트 결함은 고친 뒤 다시 검증했다.

**종료 조건**

| 항목 | 결과 |
| --- | --- |
| 5090, 스톡 Planning simulator | 통과. 91, 225, 417m 경로를 도착까지 주행, 출력 10Hz |
| 5090, Diffusion Planner(TensorRT) Planning simulator | 통과. 같은 3개 경로 도착, `inference_time_ms` 중앙값 8.8ms |
| 5090, CenterPoint(TensorRT) Logging simulator | 통과(호스트 `net.core.rmem_max` 상향 전제). 정상일 때 검출 리스트 9.1~10.2Hz, 비어 있지 않은 비율 92~100%, `processing_time_ms` 3.5~3.9ms. 샘플 bag의 128채널 상단 라이다 클라우드가 자주 들어오던 플레이크의 **원인은 CycloneDDS 수신 버퍼가 작아서**였다(메시지 약 760KB, 기본 `rmem_max`로는 소켓당 425984바이트). 같은 날 같은 호스트에서 설정 하나만 바꿔 비교했다(0.2배속, 5회씩): 버퍼 10MB 5/5 정상(상단 라이다 10Hz, "nullptr, skipping" 0건), 이전 실효값(약 416KB)으로 되돌리면 0/5(실행마다 296~297건). 기본 호출(1.0배속)도 3/3 정상. sysctl 없이는 여전히 비정상으로 끝나며, 스크립트가 시작 때 경고한다. 영구 설정은 사용자가 `/etc/sysctl.d`에 넣어야 한다 |
| p150a, Diffusion Planner 서버 | 통과. 서버 총 26.5ms(디바이스 21.0ms), 기준 궤적과 ADE/FDE 0.0079/0.0192m |
| p150a, CenterPoint 서버 | 통과(base, tiny). 샘플 24.0ms / 14.3ms, PandaSet 2-sweep 클라우드 56.4ms / 47.0ms |

**플랜에 반영할 것**

- 가장 큰 불확실성이던 5090(sm_120)의 TensorRT 10.8은 문제가 없었다. DP, CenterPoint(base, tiny), YOLOX, 신호등 모델의 엔진이 모두 빌드되어 돌고, 수치는 onnxruntime과 TF32/fp16 허용 오차(rel-L2 1e-7~1.2e-2) 안에서 일치한다. 예외: 고정 범위 int8 YOLOX는 fp32 대비 cosine 0.94/0.78이고 sm_120 int8 커널 문제와 분리하지 못했으며, YOLOX-tiny와 보행자 신호 분류기는 ORT 기준이 없다. 또 **Diffusion Planner 엔진은 Autoware 플러그인(`IPluginV3`)을 아예 쓰지 않는다**. 위 정찰 결과의 "플러그인이 가장 큰 불확실성"은 해소되었다.
- 이미지의 Diffusion Planner와 CenterPoint는 `9ceaccf`와 소스가 같다. 오버레이는 12개 패키지가 다른 부분과 Phase 1에서 고칠 부분을 담는다. 55개 패키지, 콜드 빌드 7분.
- 호스트 `net.core.rmem_max`(212992) 때문에 이미지의 기본 CycloneDDS 설정으로는 모든 ROS 2 프로세스가 죽는다. 레포의 완화 설정을 자동으로 쓴다. 그런데 이 작은 버퍼가 로깅 시뮬레이터 플레이크의 원인이기도 했다. 인지 작업에는 `sudo sysctl -w net.core.rmem_max=2147483647`이 사실상 필수다(Planning simulator와 TT 서버는 필요 없다).
- `planning_setting:=diffusion_planner`는 이미지에 없는 `ros-humble-demo-nodes-cpp`를 요구해서, 스크립트가 컨테이너마다 apt로 설치한다. Phase 1에서 파생 이미지를 만드는 것이 낫다(사용자 결정).
- 이 Autoware 버전의 최종 플래너 출력 토픽은 `/planning/trajectory`다(`/planning/scenario_planning/trajectory`는 없다).
- 이 머신에서 다시 잰 서버 부팅(펌웨어 19.15.0.0, 단일 측정): Diffusion Planner 콜드 120초 / 웜 9.3초, CenterPoint 콜드 30초(tiny 24초) / 웜 12.3초. Phase 5의 모델 교체 장면은 웜 9~13초를 기준으로 설계한다.
- Autoware 컨테이너는 TT 서버의 루프백 포트에 닿지 못한다. `ttserve.sh --attach-net ttaw`로 서버 컨테이너를 Autoware 네트워크에 붙이는 경로를 추가하고 실제 칩에서 확인했다(Phase 1 선행 조건 해결).
- 정지된 앞차가 있을 때 Diffusion Planner는 3번 모두 앞차와 겹쳤다(60m 지점 배치: 앞차 중심에서 3.5m, 0.17m에 멈춰 차량 점유 영역 안, 40m 지점 배치: 최근접 중심 거리 1.26m로 일부 겹친 채 통과). 스톡 플래너는 2번 모두 4.9m 앞에서 정지했다. 시뮬레이터에는 충돌 모델이 없고 실행마다 다르다. Phase 2/3의 기준선으로 삼을지 결정이 필요하다. 같은 장면을 더 늘려 다시 쟀다(더미 차량과 보행자, `docs/phase0/autoware.md` 마지막 절): 횡단 보행자 2명, 차선 안에 서 있는 보행자, 느린 앞차는 두 플래너 모두 멈추거나 따라가며 겹치지 않았다. 차선 안의 정지 차량만 Diffusion Planner가 들이받는다(겹침 -1.8m, 스톡은 4.9m 앞에서 정지). 모델의 행동이라 TT 백엔드도 같을 것으로 보이며 Phase 2에서 같은 장면으로 확인한다.

**사용자 결정이 필요한 것**

- 호스트 설정 영구화: 지금 `rmem_max`는 런타임 값이라 재부팅하면 212992로 돌아가 로깅 시뮬레이터가 다시 비정상이 된다. `echo 'net.core.rmem_max=2147483647' | sudo tee /etc/sysctl.d/99-ttaw-dds.conf`로 영구화한다(sudo 필요). 플레이크 실험 자체는 끝났다. 근거는 `docs/phase0/autoware.md`의 "Known problems" 1번이다.
- Autoware 파생 이미지(`ros-humble-demo-nodes-cpp` 포함) 도입 여부.
- 법무 검토 목록: PandaSet HF 미러, CC BY 4.0과 Dataset Terms, 샘플 rosbag, PandaSet 카메라 프레임(번호판이 식별된다).
- `tt update`의 부작용 정리: 깨진 `~/.local/bin/tt-smi`와 `~/.tenstorrent-venv/bin/hf`, 실패 상태의 `tenstorrent-hugepages.service`, 오래된 DKMS 2.5.0 항목. 사용자의 다른 실험들(다른 tt-metal 체크아웃과 `tt-model` 이미지)은 펌웨어 19.15.0.0에서 시험하지 않았다.

## 참고

- 포팅 모델 컬렉션: https://huggingface.co/collections/changh95/autoware
- Diffusion Planner (p150): https://huggingface.co/changh95/diffusion-planner-p150
- CenterPoint (p150): https://huggingface.co/changh95/centerpoint-p150
- BEVFormer (p150): https://huggingface.co/changh95/bevformer-p150
