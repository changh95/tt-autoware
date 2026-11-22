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
- [x] 데이터 준비: Autoware 샘플 맵(Planning simulator용), Autoware 샘플 rosbag, PandaSet 일부를 ROS 2 bag으로 변환(카메라 6대 + LiDAR, CC BY 4.0).
  - 진행: 샘플 맵·rosbag·ML 모델 5종과 PandaSet 2개 시퀀스(019, 090) 원본 추출·검증은 끝났다. ROS 2 bag 변환은 Phase 3의 변환기 작업으로 넘긴다(계약은 `docs/phase0/data.md` 6장).
  - 갱신(Phase 3, 2026-11-22): 변환기(`scripts/autoware/pandaset_to_bag.py`)를 만들어 두 시퀀스를 라이다 트랙(`pandaset_019`, `pandaset_090`, 각 80프레임)과 카메라 트랙(`pandaset_*_camera`, 6대 x 16 키프레임)으로 변환했다. 라이다 bag은 TensorRT와 TT CenterPoint 노드가 실제로 소비했고, 카메라 bag은 구독자 수준(메시지 수, 주기, TF, 이미지 픽셀)까지만 확인했다(어떤 노드도 아직 소비하지 않았다). 근거는 `docs/phase3/README.md` 10절과 14절.

종료 조건: 5090에서 기본 TensorRT 구성으로 두 시뮬레이터가 돌고, p150a에서 Diffusion Planner와 CenterPoint 서버가 각각 샘플 요청에 응답한다.

### Phase 1. 백엔드 교체 패턴 정의 (Diffusion Planner로 레퍼런스 구현)

- [x] `autoware_diffusion_planner` 노드에 `backend` 파라미터를 추가한다. `tt`일 때는 TensorRT 추론 대신 p150a 서버로 15개 입력 텐서를 보낸다. 텐서 생성(`create_input_data()`)은 노드 것을 그대로 쓴다.
  - 한 일: `model.backend`는 이미 있어서 새 값 `tt`와 구현(`TtInference`, 서버 호출 어댑터)을 더했다. 텐서 생성과 후처리는 그대로이고, 서버가 원시 텐서를 받아 스스로 정규화하므로 `tt`일 때만 노드의 `normalize_input_data`를 건너뛴다. 새 파라미터는 `model.tt.server_url`과 `model.tt.request_timeout_ms`(기본 80, 잠정)이다.
  - 검증: GPU 없는 컨테이너에서 빌드했고 planner gtest 139개가 0 실패다(기존 118개 그대로 통과, 신규 21개). 실제 서버에 대해 요청 계약을 확인했고(1.75MB 본문, 두 샘플 모두 HTTP 200, ADE/FDE 0.0079/0.0192m, 0.0089/0.0015m) Planning simulator closed loop가 `backend: tt`로 도착했다(아래 실행 결과).
  - 미검증: TT 궤적이 TensorRT 궤적과 같은지(Phase 2), 노드의 C++ npz 작성기가 만든 실제 장면 요청을 파이썬 클라이언트 것과 비트 단위로 비교하는 것(폐루프의 모든 요청이 200으로 응답한 것까지만 확인), 서버의 503·500 응답.
- [x] 후처리 중복을 정리한다. TT 서버는 속도 스무딩과 force stop 같은 노드의 후처리까지 수행하므로, 노드 쪽 후처리를 건너뛸지 서버에서 원시 출력을 받을지 하나로 정한다. 방향지시등 유지 시간처럼 서버가 상태를 갖지 않는 부분은 노드에 남긴다.
  - 결정: 서버에는 `stopping_threshold=0`, `velocity_smoothing_window=1`, `output_format=npz`를 요청해 원시 포즈와 이웃 예측, 원시 방향지시등 로짓을 받고, 속도 스무딩·force stop·가속도·방향지시등 유지는 노드의 기존 코드로 한 번만 돌린다.
  - 검증: 실제 서버 응답을 두 장면(이웃 88개, 12개)에서 녹화해 노드 후처리 결과와 서버 자체 컬럼을 비교했다. 위치·yaw·속도·가속도 최대 차이가 5e-5 이내이고 이는 서버 JSON의 소수 4자리 반올림 수준이다. `meta.force_stop`은 threshold 0에서 항상 false였다.
  - 미검증(Phase 2): 이 비교는 같은 TT 네트워크 출력에서 나온 두 계산끼리의 비교라서 TT 궤적이 TensorRT와 같다는 증거는 아니다.
- [x] 공용 클라이언트 라이브러리를 만든다: 타임아웃, 헬스 체크, 서버가 죽었을 때의 동작. 이후 모든 모듈이 이걸 재사용한다.
  - 한 일: `overlay/src/autoware_tt_client`(ROS 비의존. libcurl, 호출당 데드라인, `/health` 프로브, Up/Down/probation/backoff 상태기계, npz 쓰기와 ZIP64 읽기), 프로브 CLI, 가짜 서버.
  - 검증: 클라이언트 gtest 49개 0 실패. 서버 장애는 노드 수준 리허설 4회(가짜 서버)와 실제 서버 컨테이너 1회(`docker network disconnect` 8.15초)로 확인했다. 감지 0.247초, 복구 1.839초(상한 2.1초 이내), 서버 컨테이너와 칩 flock은 그대로였고(`flock -n` 4회 모두 held), 노드는 죽지 않았으며(사이클 간격 최대 0.146초), 복구 후 `inference_status`는 재시작 없이 OK로 돌아왔다.
  - 장애 시 동작: 그 주기에는 아무것도 발행하지 않고 ERROR 진단만 낸다(TensorRT 폴백과 마지막 궤적 유지는 없음). 그러면 Autoware가 `/planning/trajectory` 타임아웃(1초)을 잡아 MRM 긴급정지를 걸고(단절 후 +0.95초) 차량은 3.65초에 선다. 서버가 돌아오면 첫 궤적 후 약 1초에 MRM이 풀리고 차량은 다시 출발해 결국 도착했다. 이 정책은 사용자 결정 대기다.
  - 미검증: 1초보다 짧은 단절, 정지 상태에서 시작하는 단절, 실제 `ttserve.sh stop`/`start` 중의 동작, 요청 처리 중 SIGTERM, 서버의 503·500 응답, 5초 keep-alive 경계에 걸린 요청.

종료 조건: `CUDA_VISIBLE_DEVICES=""`로 노드가 빌드·실행되고, TensorRT 대비 바뀐 코드 줄 수를 기록한다. 이 diff가 부스 화면의 재료가 된다.

결과(2026-11-21): 케이스 A(GPU 장치와 드라이버가 없는 컨테이너, CUDA 툴킷과 TensorRT 라이브러리는 이미지에 남음) 기준으로 충족했고, 줄 수는 노드 프로덕션 코드 439줄로 기록했다. 사용자 결정(2026-11-21): 케이스 A(CUDA 없이 돌아가는 것)로 충분하다. 서버 왕복 지연 규칙 (a)의 기준은 40ms에서 50ms로 올렸고(측정 유휴 p99 42.86ms), 이로써 세 조건이 모두 통과해 `request_timeout_ms` 기본값 80ms를 확정한다. 아래 "Phase 1 실행 결과"에 근거가 있다.

### Phase 2. Planning simulator closed loop (Diffusion Planner)

- [x] 같은 맵과 같은 경로 세트를 `backend:=tensorrt`와 `backend:=tt`로 각각 달려 궤적을 비교한다. 모델 카드는 fp32 CPU 레퍼런스와만 비교했으므로, TensorRT 대비 비교는 이 단계에서 새로 채운다.
  - 결과: 세 경로(short 3회, medium 2회, long 1회; 목적지는 하나이고 출발점이 셋)를 두 백엔드로 달렸고, TensorRT 기준 bag 3개의 입력을 TT·TensorRT 노드에 그대로 재생하는 개루프 비교도 했다. TT는 TensorRT와 같지 않다. 폐루프 자차 경로 차이는 Hausdorff 0.19~0.30m(대부분 정지 지점이고 TT가 약 0.25m 더 가서 선다)로 같은 백엔드끼리의 0.006~0.065m보다 크다. 개루프에서는 프레임의 95~99%가 8초 전체에서 0.1m 안이고(위치 오차 중앙값 1.6~2.1cm), 0.5~0.9m의 큰 차이는 출발 순간, 정지 지점, 몇몇 짧은 구간의 1.3% 이하 프레임에서만 나온다. 정지/출발 판정과 방향지시등 판정은 2,344프레임 중 각각 1프레임만 다르다.
- [x] 서버 왕복을 포함한 계획 1회 지연을 측정하고 10Hz 주기 안에 드는지 확인한다.
  - 결과: TT 폐루프 6회에서 노드 `inference_time_ms` 중앙값 39.71~39.90ms(TensorRT 8.79~9.04), `processing_time_ms` 43.50~43.67ms(TensorRT 12.23~12.62), 최댓값 46.03ms로 100ms 중 44% 안팎이다. `/planning/trajectory`는 10.000~10.002Hz, 주기 p99 101.45~101.93ms, 110ms 초과 0/3,593이다. 서버 쪽 지연 분포는 이번에 새로 재지 않았다(서버가 시간을 기록하지 않는다).
- [x] dummy 차량·보행자를 넣은 시나리오 몇 개로 정지·회피 동작을 확인한다.
  - 결과: 장면 8개(빈 도로, 횡단 보행자, 차, 혼합, 차선 안 정지 차량, 차선 안 보행자, 느린 앞차, 주변 교통 10대)를 두 백엔드로 한 번씩 돌렸다. 차선 안 보행자 앞에서 정지(간격 6.3~6.4m), 느린 앞차 추종, 차선 옆 차와 보행자 통과(여유 1.85~2.13m)는 두 백엔드가 같다. 차선 안의 정지 차량은 두 백엔드 모두 피하지 않는다(겹침 -1.77m TT, -1.76m TensorRT, 모델 특성으로 사용자가 결정). 주변 교통 10대 장면에서 TT는 충돌 보고 0건으로 도착했다.

종료 조건: GPU를 가린 상태로 정한 목적지들을 완주하고 계획 주기를 유지한다.

결과(2026-11-21): 케이스 A(GPU 장치와 드라이버가 없는 컨테이너) 기준으로 충족했다. TT 폐루프 6회(short 3, medium 2, long 1)가 모두 ARRIVED이고, 계획 주기 유지 6회 모두, GPU를 가린 상태 14회(폐루프 6 + 장면 8) 모두다. TensorRT는 6회 중 5회 도착했다. short의 한 번은 목표에서 종방향 1.017m에 멈춰 ARRIVED가 나지 않았다. 미션 플래너의 도착 허용치(종방향 1.0m)가 TensorRT의 정지 지점(종방향 0.93~1.02m) 바로 위에 있고 TT는 0.72~0.78m에 선다(12회 모두 이 허용치와 일치하지만 허용치를 바꿔 본 실험은 없다). 한 머신, 한 번의 측정 세션(70분), 반복 1~3회라 통계가 아니고, 개루프 기준 bag은 이웃 객체가 없는 빈 도로를 부하 속에서 녹화한 것이다. 80ms 타임아웃은 약 9,990건 중 3번 났다(폐루프 0번, 정상 운용 중 2번, 스택 종료 중 1번, 원인 미확인). 기본값 80ms는 유지한다(사용자 결정). 서버는 SIGTERM으로 내렸고 칩은 깨끗이 반납했다. 근거와 한계는 `docs/phase2/README.md`.

### Phase 3. Perception 모듈 단위 검증 (Logging simulator, 하이브리드)

- [ ] 검증 대상 모듈 하나만 TT로, 나머지는 TensorRT로 돌린다.
  - 상태: CenterPoint는 했다. 로깅 시뮬레이터에서 CenterPoint 노드만 `backend: tt`로 바꾸고 GPU를 가린 컨테이너에서 돌렸고, 같은 두 인자(`occupancy_grid_map_method:=laserscan_based`, `use_traffic_light_recognition:=false`)로 TensorRT 기준선도 다시 돌렸다. 이 두 인자 때문에 이 스택에는 GPU가 필요한 다른 모듈이 없어서 "나머지는 TensorRT"가 아니라 "나머지도 GPU 없이"로 돈다. 카메라·퓨전은 아직이다. YOLOX는 이 줄을 쓸 당시(Phase 3a)에는 아직이었고, 그 뒤 단독 replay 기준으로 노드 백엔드를 만들고(Phase 3b) 칩 측정 세션 p3b_w1에서 실제 TT 서버로 돌렸다(아래 '갱신' 두 줄). 로깅 시뮬레이터 통합 실행은 YOLOX는 아직이다.
- [ ] 순서: CenterPoint(Autoware 기존 파라미터 `lidar_detection_model`로 base/tiny 전환) → 카메라·퓨전 3D 검출(BEVFormer 등, PandaSet bag) → YOLOX.
  - 상태: 1번 CenterPoint는 끝났다(아래). 2번 BEVFormer: TT 패키지는 받아서 검증했지만(`changh95/bevformer-p150@ebb837a`) **TensorRT 기준선을 구할 수 없다**(Autoware의 `bevformer_small.onnx` 링크가 죽었고 어디에도 없다 — recon 보고, 독립 재검증 안 함). 노드의 `tt` 백엔드도 아직 없다. 3번 YOLOX: **TT 패키지가 있다**(`changh95/yolox-p150@c8ee921`, Autoware 기본 모델 YOLOX-s+ seg16 그대로이고 가중치 ONNX가 로컬 것과 바이트 단위로 같다 — recon 보고, 독립 재검증 안 함). 노드 백엔드는 이 줄을 쓸 당시(Phase 3a)에는 없었고 지금은 있다(아래 '갱신' 줄). 정찰 결과는 YOLOX를 먼저 하는 편이 싸다(이미지만 필요하고 TensorRT 기준선이 로컬에 있다). 계획과 블로커는 `docs/phase3/README.md` 14절.
  - 갱신(Phase 3b YOLOX, 2026-11-22, 칩 없이 빌드·리허설까지): YOLOX 노드에 `backend: tt`를 만들었다(`overlay/patches/0003-yolox-tt-backend.patch`, 호스트 전용 `TtBackend`와 `TrtYoloXDetector::detect_with`, 노드 production 코드 814줄 변경(리뷰 반영 뒤), 새 gtest 32개와 기존 테스트 그대로, 클래스 레이아웃 불변을 컴파일러와 `nm`으로 확인). 80프레임 10Hz PandaSet 카메라 bag 6개(`pandaset_to_bag.py --track yolox`), TensorRT 기준선(GPU 사용, 칩 아님: 80/80 프레임, 2,949 ROI, 패치한 패키지의 TensorRT 경로와 출력이 완전히 같음), fp32 CPU 레퍼런스와 TensorRT int8의 거리(재현율 0.9586, 정밀도 0.9525, 마스크 0.9833)를 구했다. 서버 쪽은 **진짜 서버 앱 + 모델 없는 StubModel**과 표준 라이브러리 가짜 서버로만 돌렸고(형식 동일성 15/15, 14/14), 비교 도구 `compare_yolox.py`, 사전 등록한 기준 `phase3b_report.py`(우리 기준이며 TT 데이터가 하나도 없을 때 적었다. 리뷰 뒤 REVISION 2로 완료성 기준 e를 더했고 기준 수치는 그대로다), 칩 측정 세션 하네스 `phase3b_matrix.sh`(가짜 서버 리허설 완료)가 준비됐다. **이 줄을 쓸 당시에는 실제 TT 서버와 칩으로 아무것도 돌리지 않았다**(칩 측정 세션은 바로 아래 줄). 그래서 그 시점에는 아래 모듈 비교 항목을 체크하지 않았다. 근거와 한계는 `docs/phase3/yolox-backend.md`(11절에 독립 리뷰 두 건과 조치)와 `docs/phase3/README.md` 17절.
  - 갱신(Phase 3b YOLOX 칩 측정 세션 p3b_w1, 2026-11-22 06:03~06:28 KST, 칩 점유 14분 57초): 위에서 만든 `backend: tt` 노드를 실제 TT 서버(`tt-model-yolox-p150-clip6`, p150a)로 돌렸다. 사전 등록한 기준(커밋 `7c912de`, 첫 preflight보다 20초 앞, 동결 사본은 저장소와 바이트 단위로 같고 `--crit-hash` 불변)으로는 **충족**이다. 게이트 셀 `p019_front`, `p090_front` 모두 a1~a4, b, c1~c6, d, e를 통과했고 보고 셀 4개도 통과했으며, GPU를 가린 TT 실행 14회가 모두 통과했다. 하네스 보고서가 아니라 원시 bag·로그에서 따로 짠 코드로 다시 계산한 수치가 `report.json`과 265개 중 265개 일치한다(세션 `$TTAW_HOME/logs/phase3b/p3b_w1`과 그 아래 재계산 `writeup/`은 git 밖이고, 서버 로그는 `$TTAW_HOME/logs/ttserve_tt-model-yolox-p150-clip6_20261121T21*`이다. 표와 명령은 `docs/phase3/yolox-backend.md` 12절). 아래 모듈 비교 항목에는 YOLOX 행만 체크했다. 근거와 한계는 `docs/phase3/README.md` 18절.
- [ ] 모듈마다 같은 bag에서 TensorRT 출력과 객체 매칭률을 비교하고, 토픽·메시지 형식이 동일한지, 주기가 유지되는지 확인한다.
  - 결과(CenterPoint만, 2026-11-21 칩 측정 세션 p3_w1): 입력 3개(샘플 bag, PandaSet 019, 090)를 TensorRT 2회와 TT base 1회로, 두 입력(샘플 bag, 019)을 tiny로, 그리고 로깅 시뮬레이터 통합 실행(TensorRT 2회, TT 1회)을 같은 bag으로 돌려 비교했다. 점수 0.5 이상, 같은 클래스, BEV 중심 거리 0.5m 이내(모델 카드의 매칭 규칙. 도구는 매칭을 양쪽 전체 목록에서 하고, 0.5 이상인지는 객체마다 자기 점수로 센다)에서 TT 대 TensorRT의 재현율/정밀도는 샘플 bag 0.9940/0.9931, PandaSet 019 0.9969/0.9958, 090 0.9982/0.9979, 통합 실행 0.9957/0.9948이고, TensorRT끼리(노이즈 하한)는 0.9974/0.9974, 0.9965/0.9962, 0.9990/0.9987, 0.9940/0.9944다. PandaSet과 통합 실행에서는 TT가 노이즈 안이고, 샘플 bag에서만 TT가 노이즈보다 0.003~0.004 낮다(tiny는 0.006). 그 차이는 TRUCK·BUS·TRAILER 클래스 경계에 몰려 있고 원인은 가리지 못했다. 위 수치는 전체 목록 매칭이다. 기준 문구를 문자 그대로 읽어 점수 0.5 이상인 객체끼리만 매칭하면(엄격한 해석) 수치가 모두 낮아지고, TT 대 TensorRT 재현율/정밀도는 샘플 bag 0.9650/0.9741, 019 0.9855/0.9894, 090 0.9856/0.9915, 통합 실행 0.9573/0.9627, TensorRT끼리는 0.9898/0.9902, 0.9888/0.9889, 0.9933/0.9925, 0.9689/0.9664다. 그러면 샘플 bag base의 재현율이 노이즈보다 0.0248 낮아 c4(노이즈 대비 0.02 이내)가 실패한다(019 -0.0033, 090 -0.0077, 통합 -0.0116, 샘플 bag tiny -0.0199, 019 tiny -0.0060은 허용 안). 객체 일치(c)가 모든 셀에서 통과한다는 말은 전체 목록 매칭에서만 맞고, 어느 해석이 사전 등록의 뜻인지는 문서에 적혀 있지 않다. 종료 조건 판정은 원래(사전 등록한) 주기 기준에서는 해석과 무관하게 같다(주기 기준 a에서 실패). 사후에 완화한 주기 기준에서는 전체 목록 매칭이면 충족이고 엄격한 해석이면 c4 때문에 미충족이다(아래 갱신 항목). 토픽·메시지 형식(타입, frame_id, QoS, 채워진 필드, `orientation_availability`)은 모든 셀에서 같다(진단 WARN의 문구만 다르다). 주기는 평균이 유지되고(TT 10.17~10.20Hz, TensorRT 10.17~10.22Hz) 클라이언트 실패(타임아웃, Down, ERROR 진단)는 0건이다. 하지만 사전 등록한 기준 중 출력 주기 p99(a1)가 샘플 bag(TT 128.2ms, 기준 120ms)과 통합 실행(131.9ms, 기준 130ms, TensorRT 122ms)에서, 누락 프레임(a3)이 샘플 bag(시작 구간의 1프레임)에서 실패한다. 샘플 bag은 입력 자체가 p99 131.8ms라 TensorRT도 같은 기준을 못 넘는다(132.1ms).
  - 갱신(CenterPoint 주기 기준 완화, 2026-11-22, **결과를 안 뒤의 사후 결정**): 사용자가 위 결과를 보고 "CenterPoint에서 우리의 구현은 RTX 5090의 TensorRT 보다 느릴 수 밖에 없다. 기준을 완화해라"라고 결정했다. 완화한 기준은 a1'(출력 주기 p99가 명목 입력 주기의 1.5배, 즉 150ms 이하이고 모든 셀에 같은 한계; TT 출력이 TensorRT보다 늦은 정도는 기준에 넣지 않는다)와 a3'(누락 프레임은 첫 2개 출력 뒤의 것만 센다)이고, a2·a4·객체 일치·형식·GPU 가림은 그대로다. 원래 기준, 원래 판정(미충족), 원래 수치는 기록에 그대로 있고 `phase3_report.py`가 두 판정을 나란히 낸다(`docs/phase3/centerpoint-criteria-revision.md`). 같은 데이터가 완화한 기준에서는 모든 셀에서 통과하고(a1' 여유 18.1~48.4ms, a3' 누락 0) 원래 기준에서는 실패한다. 완화한 기준이 잡지 못하는 것: 150ms까지의 p99 정지, 일정한 지연(통합 실행에서 TT 출력이 TensorRT보다 약 88ms 늦고(중앙값 차이 87.9ms, 출력 하나씩 짝지은 차이의 중앙값 81.3ms) 이 지연은 어떤 기준에도 들어 있지 않은 실제 비용이다), 통합 실행의 p99 초과분(131.9ms 대 TensorRT 122ms), 처음 2개 출력에서의 프레임 손실. 객체 일치(c)의 두 해석(결정 6)은 그대로 열려 있고, 엄격한 해석에서는 샘플 bag base의 c4가 실패해 종료 조건이 미충족이다.
  - 결과(YOLOX만, 2026-11-22 칩 측정 세션 p3b_w1): 6개 셀(PandaSet 019·090의 앞·왼앞·오른앞 카메라, 셀당 80프레임 8초, 게이트는 `p019_front`·`p090_front`)에서 TT(무손실 npy, 0.2배속)를 TensorRT int8과 비교했다. 매칭은 양쪽 ROI 전체, 같은 라벨, IoU 0.5 이상이고 점수 구간은 없다. **TT 대 TensorRT는 fp32 CPU 레퍼런스 대 TensorRT(바닥)와 같다.** 게이트 셀의 재현율/정밀도/점수 오차 p95/마스크 일치는 TT가 0.9569/0.9534/0.0433/0.9833(019)과 0.9483/0.9307/0.0527/0.9878(090), 바닥이 0.9586/0.9525/0.0448/0.9833과 0.9483/0.9276/0.0547/0.9877이며, 6개 셀에서 TT가 바닥보다 낮은 정도는 재현율 최대 0.0024다. TT 대 fp32 레퍼런스는 재현율 0.987~0.995, 정밀도 0.990~0.996, 점수 오차 p95 0.006~0.007, 마스크 0.996~0.999다(모델 카드 기준 0.95/0.95/0.05/0.99. 점수 기준은 카드가 최대값인데 우리는 p95로 완화했고, 최대값은 셀별로 0.021~0.217이라 카드 문구 그대로면 6개 중 5개 셀이 미달이다). TensorRT int8의 반복도 TT 무손실 반복도 메시지 단위로 바이트가 같고(게이트 셀 둘), 그래서 노이즈 하한이 0이라 바닥은 fp32 레퍼런스다. `relu` 수치 모드의 레퍼런스(음성 대조)는 정밀도 0.6034로 c1~c4를 모두 어긴다. 토픽·메시지 형식은 같다(40개 필드, 불일치 0, TT는 `debug/tt/*` 3개만 더함). JPEG 패스(10Hz, 마감 100ms)는 클라이언트 실패 0건, 출력 주기 p99 101.6~105.1ms(TensorRT 104.1~107.1ms)이고 평균 10.41Hz는 TensorRT와 같다(정상 상태는 둘 다 10.00Hz이고 평균은 시작할 때 몰려 나온 프레임 때문이다). 서버 왕복 p50 28.4~29.7ms·최대 35.5ms, 노드 콜백 p50 41ms(TensorRT 8~11ms)다.
  - [x] YOLOX 행(모듈별 TT 대 TensorRT 비교표): 끝났다(위 결과와 `docs/phase3/yolox-backend.md` 12절의 표). 이 항목 전체는 체크하지 않는다. 카메라·퓨전은 TensorRT 기준선이 없고(BEVFormer) CenterPoint는 3a에서 원래 주기 기준으로는 미충족이고 사용자가 사후에 완화한 기준으로는 충족이다.
  - 미검증(YOLOX): 정답 라벨 대비 정확도, JPEG 패스 반복(셀당 1회), 웜 부팅, 부하 중 지연, 서버 장애 상황, 로깅 시뮬레이터 통합, 카메라 여러 대, 압축 원본 패스스루와 q100.
  - 미검증: 정답 라벨 대비 정확도, TT 반복(셀당 1회), 부하 중 지연, 서버 장애 상황, 통합 실행의 tiny.
- [x] CenterPoint base는 호스트 전처리·후처리 때문에 Python 호출 기준 약 173ms라, tiny로 갈지 호스트 최적화를 할지 이 단계에서 정한다.
  - 결정(2026-11-22, 사용자가 뒤집을 수 있다): base를 기본으로 두고, tiny는 `lidar_detection_model:=centerpoint/centerpoint_tiny`로 고를 수 있게 둔다(서버를 다시 띄워야 하고 웜 12.8초). 호스트 최적화는 지금 하지 않는다.
  - 근거: 173ms는 모델 카드 초판 값이었고(위 "Phase 0 정찰 결과"), 이 머신에서 샘플 bag(점 21만 개)의 노드 콜백은 p50 75.8ms, p99 81.6ms, 최대 82.4ms로 100ms 주기 안이다. tiny는 7~16ms 빠를 뿐이고(디바이스·후처리 몫), 요청 디코딩 23.4ms는 같다. 서버 총 63.9ms 중 호스트 쪽(디코딩 23.4, 전처리 22.4, 후처리 2.3)이 75%다. tiny는 base와 재현율 0.85로만 일치하는 다른 모델이다(TensorRT도 똑같다). 노드 쪽 범위 자르기는 바이트를 최대 12%만 줄이고, 서버의 raw 옥텟 경로는 서버 소유자의 결정이다. 스트림 요청 방식으로 바이트는 이미 사전 누적 요청의 37.5%다. 호스트 CPU를 서버 네 개가 나눠 쓰는 Phase 6에서 다시 본다.
- [x] localization을 돌리지 않으므로, bag에 기록된 pose를 Autoware 자차 위치로 쓰는 방법을 확정한다.
  - 결정: 변환기가 bag에 `/tf` `world→base_link`(라이다 스탬프마다 10Hz, 회전 `q_wl⊗Rz(+90°)`, z 오프셋 기본 0)와 정적 `map→world` 항등을 넣고, 클라우드는 스탬프보다 50ms 늦게 저장한다(TF 경합 방지). PandaSet에서는 localization을 돌리지 않는다. 샘플 bag은 반대로 localization(GNSS 초기화, NDT, EKF)을 켠 스택에서 `/tf`를 녹화해 쓴다(앞 3.08초는 `map→base_link`가 없어 두 백엔드 모두 검출이 없다).
  - 검증: 변환기 호스트 검사(점 850만 개를 bag의 TF로 월드로 되돌려 원본과 1.05e-5m 이내)와 리뷰어의 독립 재유도, 그리고 실제 노드가 두 시퀀스에서 클라우드 80개마다 검출 리스트 80개를 낸 것(TensorRT와 TT 모두).
  - 미확정: 카메라 트랙의 can_bus와 `LIDAR_TOP` 높이, z 오프셋(0 대 -0.29m, `_z029` bag은 있으나 돌리지 않았다), 두 번째 라이다(`_d01`), bag 반복 재생(TF는 유지되지만 반복마다 첫 프레임이 시간 역행을 본다), pose의 정확도.

종료 조건: 모듈별 TT 대 TensorRT 비교표가 있고, 각 모듈이 GPU 없이 동작한다.

결과(2026-11-21, 칩 측정 세션 p3_w1 14:37Z~15:01Z): CenterPoint 모듈만 했고, 사전 등록한 원래 기준으로는 **미충족**이고, 사용자가 결과를 안 뒤(2026-11-22)에 완화한 주기 기준으로는 **충족**이다(사후 결정, 위 '갱신' 항목과 `docs/phase3/centerpoint-criteria-revision.md`). 서버 호출(계약 확인 18/18과 실제 노드 12/12, base와 tiny), 형식 동일성, GPU 가림(TT 6회 모두, 케이스 A)은 모든 셀에서 통과했고, 객체 일치(재현율·정밀도 0.95 이상, 점수 오차 p95 0.05 이하, TensorRT 노이즈 대비 0.02 이내)는 도구가 구현한 전체 목록 매칭에서 모든 셀에서 통과했지만 점수 0.5 이상끼리만 매칭하는 엄격한 해석에서는 샘플 bag base의 c4가 실패한다(재현율 -0.0248, 위 항목). 출력 주기는 원래 기준에서 두 셀에서 실패했다(위 항목). 완화한 기준에서는 객체 일치(c)를 도구가 구현한 전체 목록 매칭으로 읽는 한 모든 셀이 통과하고, 엄격한 해석(결정 6)에서는 샘플 bag base의 c4 때문에 여전히 미충족이다. PLAN이 쓴 종료 조건 문구("모듈별 TT 대 TensorRT 비교표가 있고, 각 모듈이 GPU 없이 동작한다")는 CenterPoint에 대해서는 충족하지만, 카메라·퓨전과 YOLOX가 아직이라(3a 시점. YOLOX는 이후 충족했고 카메라·퓨전 3D는 열려 있다) Phase 3 전체로는 충족하지 않는다. CenterPoint 행은 완화한 기준에서도 충족이고, Phase 3 종료 조건 전체는 카메라·퓨전 3D가 열려 있는 동안 체크하지 않는다. 지연: 노드 콜백 p50 75.8ms(샘플 bag, 점 21만 개), PandaSet 45~47ms(TensorRT 3.5ms), 서버 왕복 p99 77.5ms·최대 79.1ms(데드라인 150ms, 통합 실행에서도 최대 87.8ms). 통합 실행에서 CenterPoint 출력은 TensorRT보다 약 88~94ms 늦고(트래커 입력은 약 60ms), 이 값은 어떤 기준에도 들어 있지 않다. 한 머신, 한 번의 측정 세션(24분), TT 1회·TensorRT 2회 반복이고 노이즈 하한은 셀당 한 쌍이라 통계가 아니다. 종료 때 생긴 일: 통합 실행에서 TT 실행의 `pointcloud_container`(TT CenterPoint 컴포넌트가 들어 있는 컨테이너)가 ctrl-c 뒤 종료 코드 -11로 죽었다(TensorRT 두 실행은 정상 종료, `motion_planning_container`는 세 실행 모두 죽는 스톡 종료 충돌). 하네스는 종료 전에 찍은 스냅샷으로 세어서 이를 놓쳤고 처음 문서도 "죽은 프로세스 0"이라고 적었다. 칩 없이(가짜 서버, 전체 스택 132회와 노드 단독 60회) 조사한 결과 **우리 노드·클라이언트의 결함이 아니다**. 종료 때 rmw 라이브러리(Cyclone DDS)를 언로드하는 스톡 종료 경합이고 TT 스택이 더 자주 드러낸다(새 전체 스택 실행에서 TT 5/20이 죽고 TensorRT는 0/20, 단측 Fisher p 0.024. TT 노드만 따로 돌리면 0/60). 코드는 바꾸지 않았다. 더 자주 드러나는 이유는 시간 측정에서 추정한 것이지 추적한 원인이 아니고, 실제 칩 서버로는 재현하지 않았다. 따라서 이 컨테이너의 종료 코드를 TT 결과로 읽지 않는다(`docs/phase3/README.md` 8절). 서버가 막 떠서 첫 요청이 느린 경우(계약 확인에서 클라이언트 측정 168.1ms)는 노드가 겪지 않았고(계약 확인이 먼저 흡수했다) 150ms 데드라인을 넘길 것으로 추정하므로 launch에 워밍업 요청이 필요하다. 하지 않은 것: 부하 중 데드라인 규칙, 서버 장애 훈련, 통합 실행의 tiny, `_d01`·`_z029` bag, 정답 라벨 대비 정확도. 근거와 한계는 `docs/phase3/README.md`.

결과(2026-11-22, 칩 측정 세션 p3b_w1 06:03~06:28 KST, 칩 점유 14분 57초): YOLOX 모듈만 했고, 사전 등록한 기준으로는 **충족**이다(게이트 셀 둘 다 a1~a4, b, c1~c6, d, e 통과, 보고 셀 4개도 통과). PLAN이 쓴 종료 조건 문구("모듈별 TT 대 TensorRT 비교표가 있고, 각 모듈이 GPU 없이 동작한다")는 YOLOX에 대해 충족하지만 Phase 3 전체로는 충족하지 않는다(카메라·퓨전은 TensorRT 기준선이 없고, CenterPoint는 3a에서 원래 주기 기준으로는 미충족이고 사후에 완화한 기준으로는 충족이다). 기준은 우리 것이고 칩 측정 세션 전에 커밋했다(`7c912de`). 무엇을 보여주고 무엇을 보여주지 않는가: 기준 c1~c4는 바닥(fp32 레퍼런스 대 TensorRT)에서 0.02를 뺀 선이고 TT는 바닥 위에 있다(차이 -0.0024~+0.0030). TensorRT ROI 10,287개 중 fp32 레퍼런스가 못 맞추는 400개와 TT가 못 맞추는 411개 가운데 377개가 같은 ROI이고 78%가 점수 0.5 미만의 경계 검출이다. 따라서 "TT가 TensorRT int8과 fp32 구현만큼 일치한다"이지 "같다"가 아니다(TT의 TensorRT 대비 절대 일치는 재현율 0.948~0.972, 정밀도 0.931~0.967, 마스크 0.954~0.988이고 기준선(fp32 대 TensorRT)과 -0.0024~+0.0030 안이며, 기준선 TensorRT는 로컬에서 만든 고정 범위 int8 엔진이라 fp32가 정답이라면 벗어난 쪽으로 보인다). 단순한 0.95 기준이었다면 `p090_front`에서 fp32 레퍼런스도 TT도 떨어진다. 배포 후보인 JPEG 패스(요청 0.6~0.7MB, 10Hz를 유지하는 쪽)는 정확도를 게이트하지 않았고 TensorRT 대비 무손실 패스보다 재현율이 0.5~2.0점 낮다. 바닥 기반 선을 가정하면 보고 셀 4개 중 2개가 미달이고(`p019_front_left` c1 -0.0013, `p090_front_left` c3 -0.0020) 게이트 셀의 여유는 얇으며(`p090_front` 재현율 +0.0018), 카드 기준(레퍼런스 대비 0.95/0.95/0.05/0.99)으로는 6개 중 5개 셀이 미달이다. 무손실(npy)은 정확하지만 콜백이 113.8ms라 10Hz를 못 지킨다. 지연: TT 출력은 TensorRT보다 정상 상태에서 약 30ms 늦고(스케줄된 입력 시각에서 47~50ms 대 17~19ms) 어떤 기준에도 들어 있지 않으며, TT 콜백의 약 80%는 호스트 작업이다(칩은 약 8ms로 추정, 1080p 프레임의 장치 시간은 기록하지 않았다). 서버: 콜드 부팅 54.5초(카드 222초, 웜 부팅은 안 쟀다), 첫 요청 50.4ms(마감 100ms 안, 3a CenterPoint의 168ms와 다르다), 계약 확인 24/24, 마감 규칙은 100ms 유지(idle p99 30.6ms, 10Hz 패스 최대 35.5ms). 다만 서버 바깥에서 140~214ms 멈춘 일이 요청 약 1,350건 중 2번 있었고(JPEG 패스에는 없음) 각각 100ms 마감에서는 타임아웃이다. 호스트는 한가했고(부하 0.5~2.5, TensorRT 기준선 쪽이 더 바빴다) 바쁜 호스트의 수치는 없다. 종료 때: 독립 노드 22회 모두 정상 종료했다(3a의 rmw 종료 충돌은 안 나타났고, 이는 독립 노드에 대한 것이며 전체 스택의 YOLOX는 돌리지 않았다). 서버는 SIGTERM으로 1.3초에 내려갔고 칩은 깨끗이 반납했다. 서버 로그에 콜드 워밍업 중 `critical` 수준 `TT_THROW` 2줄이 있었고 원인은 조사하지 않았다. 하네스는 `deviations.txt`를 비워 뒀지만 부하 게이트 중단(1분 부하 3.61)과 실패한 preflight(원인 기록 없음)가 있었다. 한 머신, 한 번의 측정 세션, 셀당 80프레임 1회(JPEG 반복 없음), 두 시퀀스와 각 세 카메라(같은 8초를 세 시점에서 본 것), 라벨 대비 정확도 없음이라 통계가 아니다. 하지 않은 것: 웜 부팅, 부하 중 지연, 카메라 여러 대, 로깅 시뮬레이터 통합, 서버 장애 훈련, 압축 원본 패스스루와 q100. 근거와 한계는 `docs/phase3/README.md` 18절과 `docs/phase3/yolox-backend.md` 12절.

사용자 결정이 필요한 것 (Phase 3):

- 객체 일치 기준(c)을 어느 매칭으로 볼지. 도구가 구현한 전체 목록 매칭에서는 모든 셀에서 통과하고, 점수 0.5 이상끼리만 매칭하는 엄격한 해석에서는 샘플 bag base의 c4가 실패한다(재현율이 노이즈보다 0.0248 낮다). 종료 판정: 원래 주기 기준에서는 어느 쪽이든 미충족이다. 완화한 주기 기준(2026-11-22, 사후 결정)에서는 전체 목록 매칭이면 충족, 엄격한 해석이면 샘플 bag base의 c4 때문에 미충족이다. 즉 이 결정(c)이 종료 판정을 가른다.
- (결정함, 2026-11-22) 출력 주기 기준: 사용자가 결과를 안 뒤에 a1'(p99 150ms 이하)와 a3'(첫 2개 출력 뒤의 누락만)로 완화했다. 사후 결정이고 원래 판정은 미충족으로 남는다. 아직 하지 않은 것: p99 출력 주기·지연을 줄이는 작업(노드 쪽 범위 자르기는 최대 12%, 서버의 raw 옥텟 경로, tiny)과, 약 88ms 지연을 기준에 넣을지.
- BEVFormer의 TensorRT 기준선: (1) fp32 CPU 레퍼런스와 비교(TensorRT와 비교는 아니다), (2) 공식 체크포인트에서 ONNX를 다시 만든다(며칠, 위험이 크다), (3) BEVDet 또는 StreamPETR을 진짜 TensorRT 대 TT 쌍으로 쓴다.
- 서버 워밍업 요청(`ttserve.sh smoke ... -n 1`)을 모든 launch 레시피에 넣는 것.
- GPU 없는 로깅 시뮬레이터에서 점유 격자를 `laserscan_based`로 바꾸고 신호등 인식을 끄는 것을 받아들일지.
- YOLOX의 사전 등록 PASS를 그대로 모듈 결과로 받을지(바닥 기준이라 "fp32 구현만큼 일치"이고 JPEG 패스의 정확도는 게이트하지 않았다), 아니면 JPEG 패스 수치로 판단할지.
- YOLOX 배포 업로드 경로: JPEG q95(10Hz 유지, 정확도 손실), 카메라 원본 JPEG 패스스루(만들지도 재지도 않았다), npy(정확하지만 10Hz 불가). q100과 패스스루를 재 볼지.
- YOLOX 마감: 100ms 유지(규칙대로) 또는 150ms(서버 바깥 140~214ms 멈춤 2번 때문이다. 150ms에서 주기가 유지되는지는 안 쟀다).
- YOLOX 서버의 웜 부팅 시간(Phase 5 교체 장면의 기준)과 카메라 여러 대·바쁜 호스트에서의 지연을 Phase 4~6에서 잴지.
- Diffusion Planner 서버와 RViz 세션을 다시 띄운다(칩 측정 세션 동안 내려 둔 상태다).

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
| Diffusion Planner 후처리 중복 | 궤적이 TensorRT와 달라짐 | Phase 1에서 정리, TensorRT 대비 비교는 Phase 2 | 노드에서만 후처리 수행. 서버에는 `stopping_threshold=0`, `velocity_smoothing_window=1`, `output_format=npz`를 요청해 원시 포즈를 받는다. 실제 서버 응답 두 장면에서 노드 후처리가 서버 자체 계산과 5e-5 이내로 일치했다(JSON 소수 4자리 반올림 수준). 같은 TT 출력끼리의 비교라서 TensorRT와의 차이는 Phase 2에서 쟀다(폐루프 자차 경로 Hausdorff 0.19~0.30m, 개루프 위치 오차 중앙값 1.6~2.1cm, `docs/phase2/README.md`) |
| 모델 교체 시 노드·서버 재시작 필요 | 교체 장면이 끊겨 보임 | Phase 5 | 캐시가 데워진 상태의 로드 시간(CenterPoint 약 7초)을 기준으로 장면을 설계하고, 화면에 교체 진행 상태를 표시 |
| Autoware 버전 불일치 | 메시지·전처리가 어긋남 | Phase 0 | 포팅 기준 커밋으로 고정 |

## 열린 결정 사항

- [ ] 전시 날짜와 장소. 정해지면 Phase별 일정을 역산한다.
- [ ] TIER IV 데이터 요청 범위: 센서 구성(LiDAR 종류, 카메라 수와 배치), bag 길이, 전시 화면 사용 허락.
- [ ] 노드와 모델의 연결 방식: HTTP 서버 호출 또는 프로세스 내 Python/C++ API. Diffusion Planner 기준 HTTP 서빙은 약 37ms, Python 호출은 약 27ms라 약 10ms 차이가 난다. (Phase 1은 HTTP로 구현했다. 노드가 보내는 1.75MB 비압축 요청에서는 서버 총 37.2ms, 그중 디코딩 13.5ms였다. 아래 "Phase 1 실행 결과" 참고.)
- [ ] 칩 1에 올릴 카메라·퓨전 모델 선택. (BEVFormer는 TensorRT 기준선을 구할 수 없어서 BEVDet·StreamPETR도 후보다. `docs/phase3/README.md` 14절.)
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
- 수치 보정: CenterPoint 173ms, 콜드 74초, 웜 7초는 모델 카드 초판 값이다. 현재 카드는 29.8ms(샘플), 44.5ms(2-sweep 프레임), 콜드 58.4초, 웜 12.8초다. Diffusion Planner는 콜드 352~358초, 웜 13~21초다. 따라서 Phase 3의 "tiny로 갈지 호스트 최적화를 할지" 결정은 사실상 필요 없고, Phase 5의 모델 교체 장면은 모델당 13~21초를 기준으로 설계한다. 이 값은 저자의 8 vCPU 호스트에서 잰 것이라 이 머신에서 다시 잰다. YOLOX는 이 머신에서 콜드 부팅 54.5초(카드 222초, 칩 측정 세션 p3b_w1)이고 웜 부팅은 아직 안 쟀다.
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
- 정지된 앞차가 있을 때 Diffusion Planner는 3번 모두 앞차와 겹쳤다(60m 지점 배치: 앞차 중심에서 3.5m, 0.17m에 멈춰 차량 점유 영역 안, 40m 지점 배치: 최근접 중심 거리 1.26m로 일부 겹친 채 통과). 스톡 플래너는 2번 모두 4.9m 앞에서 정지했다. 시뮬레이터에는 충돌 모델이 없고 실행마다 다르다. Phase 2/3의 기준선으로 삼을지 결정이 필요하다. 같은 장면을 더 늘려 다시 쟀다(더미 차량과 보행자, `docs/phase0/autoware.md` 마지막 절): 횡단 보행자 2명, 차선 안에 서 있는 보행자, 느린 앞차는 두 플래너 모두 멈추거나 따라가며 겹치지 않았다. 차선 안의 정지 차량만 Diffusion Planner가 들이받는다(겹침 -1.8m, 스톡은 4.9m 앞에서 정지). 모델의 행동이라 TT 백엔드도 같을 것으로 보였고, Phase 2에서 같은 장면으로 확인했다(2026-11-21): TT도 겹쳤다(-1.77m, 같은 날 TensorRT -1.76m, `docs/phase2/README.md`).

**사용자 결정이 필요한 것**

- 호스트 설정 영구화: 끝났다(사용자가 2026-11-21 11:48에 `/etc/sysctl.d/99-ttaw-dds.conf`를 만들었다. 내용 `net.core.rmem_max=2147483647`, 재부팅 후에도 유지된다). 플레이크 실험 자체도 끝났다. 근거는 `docs/phase0/autoware.md`의 "Known problems" 1번이다.
- Autoware 파생 이미지(`ros-humble-demo-nodes-cpp` 포함) 도입 여부.
- 법무 검토 목록: PandaSet HF 미러, CC BY 4.0과 Dataset Terms, 샘플 rosbag, PandaSet 카메라 프레임(번호판이 식별된다).
- `tt update`의 부작용 정리: 깨진 `~/.local/bin/tt-smi`와 `~/.tenstorrent-venv/bin/hf`, 실패 상태의 `tenstorrent-hugepages.service`, 오래된 DKMS 2.5.0 항목. 사용자의 다른 실험들(다른 tt-metal 체크아웃과 `tt-model` 이미지)은 펌웨어 19.15.0.0에서 시험하지 않았다.

## Phase 1 실행 결과 (2026-11-21)

자세한 근거와 측정값은 `docs/phase1/README.md`(실행 기록), `docs/phase1/design.md`(설계), `docs/phase1/backend-diff.md`(바뀐 줄 수 표)에 있다. 칩이 필요한 일(실제 서버 요청 계약, 지연, 폐루프, 장애 드릴)은 서버를 한 번 띄운 측정 세션(약 12분, 서버 기동 9.3초, 종료는 SIGTERM 한 번 1.3초)에서 한꺼번에 했고, 나머지는 칩 없이 GPU 없는 컨테이너에서 했다. 사용자의 RViz 세션 `ttaw-aw-viz`는 건드리지 않았다.

**종료 조건**

| 항목 | 결과 |
| --- | --- |
| `CUDA_VISIBLE_DEVICES=""`로 노드 빌드·실행 | 통과(케이스 A). 빌드와 테스트는 GPU 장치 없는 컨테이너(`--no-gpu`)에서, 시뮬레이터는 `/dev/nvidia*`가 없고 `CUDA_VISIBLE_DEVICES`가 빈 컨테이너에서 했다. Planning simulator closed loop(`--backend tt --no-gpu --route short`)가 도착했다: 90.65m, 34.6초(TensorRT 기준 90.4m), 한 번 더 돌린 실행도 90.62m 도착. `Inference will be disabled`, `Model not loaded`, `cudaError` 0줄, 죽은 프로세스 0개. 케이스 A에서는 TensorRT 라이브러리가 로드 때 `libcuda.so.1`을 두 번 찾는다(드라이버가 없으면 무해). 이것까지 없애려면 케이스 B가 필요하다 |
| TensorRT 대비 바뀐 코드 줄 수 | 기록. Autoware 노드 프로덕션 코드 439줄(추가 430, 삭제 9, 빈 줄·주석 제외 333). 표는 아래 |
| 서버 왕복을 포함한 계획 1회 지연(Phase 2에서 본격 측정, 여기서는 규칙 판정용) | 노드의 `inference_time_ms` 중앙값 40.4ms(TensorRT 8.8ms), `processing_time_ms` 중앙값 44.3ms(TensorRT 12.3~12.5ms), `/planning/trajectory` 10.001Hz. 100ms 주기 안이다 |
| 서버 장애 시 동작 | 통과. 실제 서버 컨테이너를 네트워크에서 8.15초 떼었다 붙이는 드릴에서 감지 0.247초, 복구 1.839초, 노드 생존, 칩 flock 유지. 차량은 MRM 긴급정지 후 재출발해 도착(90.79m) |

**바뀐 코드 줄 수** (`scripts/autoware/count_backend_diff.sh`, 실제 diff를 두 경로로 구해 일치할 때만 출력. 추가+삭제, "코드"는 빈 줄과 주석 전용 줄 제외)

| 행 | 내용 | 줄 | 코드 |
| --- | --- | --- | --- |
| **H** | **Autoware 노드, 프로덕션 코드** (어댑터 360줄 + 기존 파일 수정 79줄) | **439** | **333** |
| T | planner 테스트와 README | 1,874 | 1,668 |
| C | 공용 클라이언트 `autoware_tt_client` (소스 1,950, 테스트 2,343, 패키지 파일 90) | 4,383 | 3,771 |
| G | 저장소 글루(스크립트, Autoware 코드 아님) | 2,667 | 2,137 |
| F | 전체 H+T+C+G | 9,363 | 7,909 |
| B1 | 기준: TensorRT 백엔드 파일. **지우지 않았다** | 1,216 | 953 |
| B2 | 기준: ONNX Runtime 백엔드 파일(이 오버레이에는 컴파일되지 않음). "백엔드 하나 추가"의 선례 | 600 | 507 |

부스 문장: **"Autoware 노드 안에서** 서버 기반 `backend: tt`를 더하는 데 바뀐 프로덕션 코드는 439줄이다. **TensorRT 코드는 지우지 않았고, 서버 쪽 Python(솔버, 후처리)은 세지 않았다.**" 비교 대상은 B1이 아니라 B2다(기존 ONNX Runtime 백엔드 600줄 대 439줄). 설계의 추정(H 약 250, F 약 1,130)보다 H는 1.8배, T·C·G는 8~16배 많았다. 추정이 테스트, 클라이언트, 글루(특히 장애 리허설과 측정 도구)를 크게 낮게 잡았다.

**만든 것**

- `autoware_diffusion_planner` 패치(`overlay/patches/0001-diffusion-planner-tt-backend.patch`): `TtInference`, `tt` 분기, 노드 파라미터, 테스트. 새 패키지 `overlay/src/autoware_tt_client`. 둘 다 저장소 안에 있고 스크립트(`scripts/autoware/overlay_sync.sh`)가 별도 워크스페이스 `aw_ws_tt`에 적용한다. Phase 0 기준선 `aw_ws`는 건드리지 않았고, 시뮬레이터 provenance가 패치된 변형임을 `BASELINE: NO (planner patched ...)`로 밝힌다.
- 시뮬레이터 스크립트에 `--backend tt`, `--tt-url`, `--no-gpu`. 서버 장애 리허설과 분석 스크립트, 실제 서버 계약 확인과 지연 측정 스크립트.
- 실제 서버 응답을 녹화한 픽스처는 저장소 밖(`$TTAW_DATA/fixtures/dp_tt/`, 3.1MB)에 있다.

**플랜에 반영할 것**

- 노드가 보내는 요청은 1.75MB(비압축 npz, base64)다. 서버 디코딩이 13.5ms(150KB 요청일 때 3.45ms), 서버 총 37.2ms다. 노드 쪽 클라이언트 왕복은 유휴일 때 p50/p95/p99/max 41.5/42.1/42.9/43.3ms, 호스트에 8코어 부하를 걸면 42.8/50.7/56.0/57.8ms(각 300회, 에러 0). 서버에 raw 텐서 경로를 추가하면 디코딩 대부분이 줄 것으로 예상하지만(측정하지 않았다) 서버 코드는 사용자 소유라 Phase 1에서는 바꾸지 않았다.
- 80ms 데드라인 규칙(설계 4.7)은 세 조건 중 (a) 유휴 p99 40ms 이하가 불합격이다(42.86ms, 가장 빠른 요청도 40.63ms라 분포 전체가 위에 있다. 40ms 기준은 150KB 요청에서 나온 것이다). (b) 부하 p99 60ms 이하(56.0)와 (c) 부하 최댓값 80ms 미만(57.8)은 통과했다. 당시에는 그래서 기본값 80ms를 잠정으로 남겼다. 폐루프 1,042사이클에서 노드의 `inference_time_ms` 최댓값은 44.8ms였고 타임아웃은 드릴 구간 밖에서 한 번도 없었다. 사용자가 2026-11-21에 규칙 (a)의 기준을 40ms에서 50ms로 올려서(40ms는 150KB 요청에서 나온 선택값이다) (a) 42.86ms도 통과가 되었고, 80ms 기본값을 확정했다. 데드라인 자체를 50ms로 줄이는 것은 아니다: 부하 중 p99가 56.0ms, 최댓값이 57.8ms라 50ms 데드라인은 정상 동작 중에도 타임아웃이 난다.
- 서버 컨테이너를 `docker network disconnect/connect`해도 컨테이너, 홀더, 칩 flock은 그대로이고 `ttaw` 주소도 유지된다(172.18.0.4). 끊긴 동안 Docker DNS가 컨테이너 이름을 잊어서 노드는 `Could not resolve host`로 Down이 된다. 가짜 서버에서 보였던 끊기기 전 요청의 뒤늦은 도착은 실제 서버에서는 보이지 않았다(완료된 요청 기준, 원인은 추적하지 않았다).
- 서버 응답의 npz 블롭은 ZIP64 로컬 헤더를 쓴다. 저장소의 가짜 서버 픽스처(`response_3_neighbors.json`)는 일반 헤더라 실제와 다르다(C++ 리더는 둘 다 읽는다). 서버는 약 5초 지나면 유휴 연결을 닫지만 10Hz에서는 연결이 계속 재사용된다. 이 서버는 `Expect: 100-continue`에 1ms 안에 답한다(헤더를 켠 측정에서도 정지 없음). 클라이언트가 헤더를 끄는 것은 안전 조치일 뿐이다.
- 서버 장애 때 Autoware는 스스로 긴급정지를 걸고 서버 복귀 후 알아서 재개한다(단절 8초 기준). 마지막 궤적 유지나 TensorRT 폴백을 넣을지는 이 관찰을 보고 정한다.
- Phase 2의 지연 비교는 같은 정의를 쓴다: 노드의 `inference_time_ms`는 `infer()` 전체 시간(인코딩, 왕복, 디코딩)이다. 노드 한 주기가 100ms 중 44ms를 쓴다.

**아직 검증하지 못한 것**

- TT 궤적과 TensorRT 궤적의 차이(Phase 2의 첫 항목), 세 경로 완주와 지연 통계, 정지 차량이 있는 장면(Phase 2).
- 서버의 503 starting과 500 응답, 요청 처리 중 SIGTERM, 1초보다 짧은 단절과 정지 상태에서 시작하는 단절, 실제 서버를 stop/start하는 경우, CPU governor의 영향, 다른 실험이 칩을 쓰는 동안의 지연(측정 세션 동안 칩은 우리만 썼다).
- 케이스 B(툴킷 없는 빌드)와 파생 이미지로 시뮬레이터를 돌려 보는 것. 폐루프는 기본 이미지와 컨테이너별 apt 설치로 돌렸다. 파생 이미지 `ttaw-autoware:humble-2.0.0-dp`는 로컬에 있지만(`docker images`로 확인) 이번 측정에 쓰이지 않았다.

**사용자 결정이 필요한 것** (대기하는 동안 아래 기본값으로 진행했다)

- CUDA 없는 상태의 정의: 케이스 A(GPU 장치와 드라이버 없이 빌드·실행, 툴킷과 TensorRT 라이브러리는 이미지에 남음)로 충분한가. 케이스 B(툴킷 없는 빌드)는 CMake와 패키지 분리에 40~60줄 정도 더 든다(추정). QB2 요구사항이 "GPU 없음"이라 A를 기본으로 했다.
- 파생 Autoware 이미지(`ros-humble-demo-nodes-cpp` 포함)를 쓸지. Dockerfile과 빌드 스크립트는 있다.
- 서버 장애 정책: 지금은 그 주기에 아무것도 발행하지 않고 ERROR 진단만 낸다(TensorRT 폴백 없음, 마지막 궤적 유지 없음). 위 관찰(긴급정지 후 자동 재개)을 보고 유지할지 정한다.
- 코드 위치: 저장소의 `overlay/`(패치와 새 패키지). 업스트림 스타일이나 CI는 고려하지 않았다. 패키지 이름은 Phase 4의 `autoware_tt`에 맞춰 바꿀 수 있다.
- 서버 변경 없음: raw 옥텟 `/predict` 경로나 원시 네트워크 출력 옵션은 서버 소유자(사용자)의 결정이다. 80ms 기본값의 선택지 넷 중 사용자가 "40ms 기준을 고친다"(50ms로)를 골랐다(2026-11-21). raw 경로와 비동기 워커는 하지 않는다.
- 부스 헤드라인: 노드 프로덕션 코드 439줄(행 H)을 대표 숫자로 쓰고 "TensorRT 코드는 지우지 않았다"와 클라이언트·테스트·글루 행을 옆에 두는 것에 동의하는지.
- 그 밖의 기본값: 가이던스 서비스 3개는 `tt`에서 효과가 없고(`success=false`로 답함), 배치 크기 1과 솔버 10스텝으로 고정이다. 시뮬레이터는 사용자의 유휴 RViz 세션 옆에서 `TTAW_SIM_ALLOW_OTHER_STACKS=1`로 돌렸다(건드리지 않았고 부하 평균은 낮았다). 이 예외를 인정할지, 기본값 "거부"로 되돌릴지.

## 참고

- 포팅 모델 컬렉션: https://huggingface.co/collections/changh95/autoware
- Diffusion Planner (p150): https://huggingface.co/changh95/diffusion-planner-p150
- CenterPoint (p150): https://huggingface.co/changh95/centerpoint-p150
- BEVFormer (p150): https://huggingface.co/changh95/bevformer-p150
