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

- [ ] Autoware 버전을 포팅 패키지들이 기준으로 삼은 autoware_universe 커밋(`9ceaccf`)에 맞춘다. 전처리·후처리가 이 커밋 기준으로 포팅되어 있다.
- [ ] tt-metal을 패키지들이 쓰는 커밋(`44d6650`)과 각 모델의 `patches/`로 고정하고, `tt` / `tt-model` CLI를 설치한다.
- [ ] Autoware를 CUDA 포함으로 빌드한다. TensorRT 기준선용이다.
- [ ] 데이터 준비: Autoware 샘플 맵(Planning simulator용), Autoware 샘플 rosbag, PandaSet 일부를 ROS 2 bag으로 변환(카메라 6대 + LiDAR, CC BY 4.0).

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

## 참고

- 포팅 모델 컬렉션: https://huggingface.co/collections/changh95/autoware
- Diffusion Planner (p150): https://huggingface.co/changh95/diffusion-planner-p150
- CenterPoint (p150): https://huggingface.co/changh95/centerpoint-p150
- BEVFormer (p150): https://huggingface.co/changh95/bevformer-p150
