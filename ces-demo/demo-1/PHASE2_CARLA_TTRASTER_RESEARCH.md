# Phase 2 Research: CARLA 1.0 + `tt-raster` on QuietBox2 (Blackhole Chip 2 & Chip 3)

> **Status (Updated 2026-12-23)**: **Phase 2 implementation COMPLETE & VERIFIED** on QuietBox2 (All 4 Blackhole Chips: Chip 0 VisionPilot + Chip 1 AutoE2E + Chip 2 & 3 CARLA 1.0 Forward-Shading Shipping `Town05_Opt` 60-car Dual-Ego @ ~5.0 FPS). See [README.md](README.md), [SETUP_QB2.md](SETUP_QB2.md), and `ces-demo/demo-1/patches/` for the reproducible build & patches. The sections below are preserved as the original 2026-12-16 pre-implementation research archive.
> **Verified Chip Allocation**:
> - **Board 0 (`p300c` #0)**: Chip 0 = VisionPilot 3-in-1 (`:20000`), Chip 1 = AutoE2E Reactive v1.0 (`:20001`) — *already verified running concurrently in Phase 1*
> - **Board 1 (`p300c` #1)**: Chip 2 & Chip 3 = **CARLA 1.0 + `/home/ttuser/experiments/tt-raster`** (100% On-Box, no external PC)

---

## 0. 핵심 팩트체크 요약 (가장 중요한 발견 5가지)

1. **`CARLA 1.0` (2026-11-17 릴리즈, tag `1.0`)은 UE 5.5가 아니라 Unreal Engine 5.8이다.**
   - UE 5.5는 구버전 `CARLA 0.10.0`이며, 공식 `CARLA 1.0` (`CARLA_1.0.tar.gz`, `carlasim/carla:1.0`)은 **UE 5.8** + **Ubuntu 24.04 공식 지원** + **네이티브 ROS 2 (`--ros2 --rmw=cyclonedds`)** + **멀티카메라 단일 Sync/Pooled Readback**을 탑재했다.
   - 단, `DefaultEngine.ini`에서 `-TargetedRHIs=SF_VULKAN_SM5`, `+TargetedRHIs=SF_VULKAN_SM6`로 SM5가 하드 비활성화되어 있어 공식 Linux Shipping 바이너리에는 **`SF_VULKAN_SM6` Deferred 셰이더만 쿠킹**되어 있다 (`-FeatureLevelES31` / `r.ForwardShading=1`은 사전 빌드 바이너리에 없음).
2. **UE 5.8 + Mesa `lavapipe` 조합은 패치 없이 부팅 즉시 SEGFAULT가 확정된다 (2가지 부트 블로커).**
   - **블로커 A (`VkPhysicalDeviceType`)**: `tt-raster`의 Mesa 패치(`0002-llvmpipe-tensix-hooks.patch`)는 `llvmpipe`만 패치하고 `lavapipe` (`lvp_device.c`)를 건드리지 않으므로 `VK_PHYSICAL_DEVICE_TYPE_CPU`를 그대로 반환한다. UE 5.8 `VulkanRHI`는 `-AllowCPUDevices`가 없거나 `DISCRETE_GPU`가 아니면 장치를 스킵하고 크래시한다.
   - **블로커 B (UE 5.8 Bindless MemoryType exact-match 버그)**: CARLA 1.0은 `r.Vulkan.Bindless.MaxResourceDescriptorCount=2097152`로 Vulkan Bindless를 사용한다. 그런데 UE 5.8 `FDeviceMemoryManager::SupportsMemoryType()`이 `propertyFlags == 0x07`(또는 `0x06`) **완전 일치(`==`)**를 검사하는 반면, Mesa `lavapipe`는 단일 메모리 타입 `0x0F` (`DEVICE_LOCAL|HOST_VISIBLE|HOST_COHERENT|HOST_CACHED`)만 노출한다. 결과적으로 UE 5.8이 런타임에 Bindless를 끄고 null 파이프라인 레이아웃으로 **첫 파이프라인 생성 시 SEGFAULT**를 낸다 → **`lvp_device.c` ~15줄 패치로 해결 가능**.
3. **`tt-raster` (`f76a123`, 2026-12-13)는 Godot 4.8 PBR을 Vulkan 1.4로 실구동하는 수준까지 성숙했다.**
   - 네이티브 `.ttinsn` 바이너리 JIT (`< 0.1 ms` 컴파일), 60 MiB L1 소프트웨어 텍스처 캐시(최대 `4096×4096`, Mipmap/Trilinear, `sampler2DArray`, `sampler2DShadow` PCF), In-L1 Visibility Buffer TBDR, `RGBA16F` HDR / `RGB10A2` / `sRGB8`, Reverse-Z 8종 깊이 비교, `dFdx`/`dFdy`, UBO/Read-Only SSBO 로워링, `2,048` 명령어 / `256 KiB cb_prog` / 61-레지스터 SSA 할당기 구현 완료.
4. **하지만 UE 5.8 CARLA 1.0을 그대로 얹으면 현재 `lp_tensix.c`에서 6개 구조적 거부(Fallback)가 즉시 발생한다.**
   - ① Nanite/VSM/Lumen/TSR/PostProcess 컴퓨트 셰이더 (CPU `lavapipe` 100%)
   - ② Deferred G-Buffer MRT (`nr_cbufs > 1`) 미지원
   - ③ BC1~BC7 압축 텍스처 미지원
   - ④ 프레임당 텍스처 상한 `TTR_MAX_TEXTURES = 16`
   - ⑤ `aniso > 1` / `active_occlusion_queries` / `R11G11B10F` RT 거부
   - ⑥ 비균일 `LOAD_OP_LOAD` 패스 거부
5. **QuietBox2 호스트 빌드 사전 준비**:
   - `/home/ttuser/experiments/tt-metal`은 `v0.85.0-dev` (`3973f4fbb0c`)로 클론만 되어 있고 미빌드(`build_Release/` 없음). 호스트에 `clang-20`, `cmake`, `ninja`, `llvm-20-dev`, `glslang-tools`, `flex`, `bison`, `xvfb` 등 빌드 툴체인 설치 필요.
   - Chip 0(VisionPilot) / Chip 1(AutoE2E)은 이미 Phase 1에서 Board 0으로 정렬 완료 → Board 1 (**Chip 2 & Chip 3**) 전체가 Phase 2 전용으로 확보됨.

---

## 1. `/home/ttuser/experiments/tt-raster` (`f76a123`) 정밀 감사

### 1.1 `lavapipe` + `lp_tensix` 오프로드 기능 vs UE 5.8 / CARLA 1.0 갭 분석

| 영역 | `tt-raster` (`f76a123`) 현재 상태 | UE 5.8 / CARLA 1.0 충돌 지점 & 코드 위치 | 심각도 |
| --- | --- | --- | :---: |
| **MRT (`nr_cbufs > 1`)** | **미지원** (`nr_cbufs == 0` 또는 `1`만 허용) | `lp_tensix.c:462-465`, `sp_tensix_shader.c:398`. UE5 Deferred BasePass는 4~6개 MRT 동시 출력 → BasePass 100% CPU 폴백 | **치명적** |
| **압축 텍스처 (`BC1~BC7`)** | **미지원** (비압축 8-bit, `RGB10A2`, `RGBA16F`, `R11G11B10F`, Shadow Depth만) | `lp_tensix.c:1660-1695`. UE5 쿠킹 텍스처 95%+가 `DXT1/3/5`, `RGTC2`(BC5), `BPTC`(BC6H/BC7) | **치명적** |
| **컴퓨트 셰이더** | **미지원** (`lavapipe` CPU 스레드 실행) | Nanite, Lumen, VSM, MegaLights, VolumetricCloud, TSR/TAA, Bloom, EyeAdaptation, GPU Skinning | **치명적** |
| **`VkPhysicalDeviceType` & 메모리 타입** | `lvp_device.c` 미패치 (`CPU`, `memoryTypeCount=1`, `0x0F`) | UE 5.8 Bindless exact-match (`0x07`/`0x06`) 실패 시 첫 파이프라인 생성에서 **SEGFAULT** | **부트 블로커** |
| **프레임당 텍스처 수** | **`TTR_MAX_TEXTURES = 16`** | `lp_tensix.c:2916`. Town04/Town10 한 패스에 50~200개 고유 텍스처 → 16개 초과 시 CPU 폴백 | **치명적** |
| **샘플러 상태 / 차원** | `2D`, `2D_ARRAY`(≤12), `2D_SHADOW`(PCF). **`aniso > 1`**, `min != mag`, `CUBE`/`3D`/`txf`/`txd`/`txq` 거부 | `lp_tensix.c:616-625, 1640-1652, 1807`. CARLA `Low`도 `r.MaxAnisotropy=4` 기본 | **높음** |
| **렌더 타겟 포맷** | `RGBA8/BGRA8`, `SRGB8`, `RGBA16F`, `RGB10A2` (**`R11G11B10F` RT 미지원**) | `lp_tensix.c:392-427`. CARLA `Low`가 `r.SceneColorFormat=3` (`R11G11B10F`) 설정 → `4`(`RGBA16F`) 또는 RT 추가 필요 | **높음** |
| **비균일 `LOAD_OP_LOAD`** | 균일 `uniform_surface()` 통과 시에만 프레임 오픈 | `lp_tensix.c:2673-2779`. Deferred Lighting, Translucency, Decals, Sky가 Clear 없이 덮어씀 | **높음** |
| **쿼리 / 스텐실 / Polygon Offset / Depth Clamp** | `active_occlusion_queries`, `stencil`, `offset_tri != 0`, `!depth_clip`, `colormask != 0xF/0x0` 거부 | `lp_tensix.c:2042-2062`. `r.AllowOcclusionQueries=1` 기본, 그림자 패스는 `depthBias` + `depthClamp` | **높음** |
| **셰이더 ISA 한계** | `2048` 명령어, `256 KiB cb_prog`, 61-reg SSA, 캐시 `shaders[64]`, `< 0.1 ms` 바이너리 JIT | UE5 마스터 머티리얼은 `shaders[64]`/61-reg/2048 명령어 초과 가능 | **중~높음** |
| **해상도 & Reverse-Z** | 최대 `2048×2048`, Reverse-Z 8종 완벽 지원, `4096×4096` 섀도우 아틀라스 sub-rect 지원 | VP `1024×512`, AE `512×512` & `1024×1024` 모두 충족 | **충족** |

### 1.2 Blackhole Chip 2 & Chip 3 엄격 격리 (`TT_VISIBLE_DEVICES=2,3`)

- **`TT_VISIBLE_DEVICES=2,3`**는 UMD(`tt-umd`) 열거 단계에서 `/dev/tenstorrent/0,1`을 아예 열지 않고 `2,3`을 내부 논리 `0,1`로 리넘버링한다. `tt-raster`의 `ChipLock` (`/tmp/ttraster-device-<id>.lock`)과 `scripts/run.sh`도 `TT_VISIBLE_DEVICES`를 읽는다.
- **절대 주의**: `TT_VISIBLE_DEVICES`를 비워두면 `ChipLock`이 전체 칩(`0..3`)을 스캔해 Chip 0/1의 VisionPilot/AutoE2E 컨테이너와 충돌한다.
- **`~/.config/tt-raster/host.env`** 영구 격리 설정:
  ```bash
  TT_RASTER_ALLOWED_NODES="2,3"
  TT_RASTER_NODE="2"
  TT_RASTER_MC_NODES="2,3"
  TT_RASTER_POOL="2,3"
  ```
- **Dispatch Core**: `multichip.cpp:31-35`는 2칩 시 자동으로 `DispatchCoreType::WORKER`를 선택한다. 1칩 테스트 시에도 `p300c` 보드 내 ETH 링크 간섭 방지를 위해 **`TTR_DISPATCH_CORE=worker`** 명시가 안전하다(칩당 110 코어, 2칩 220 워커 코어).
- **In-Process Direct Open (`TTR_LP=tensix`)**: CARLA 1.0은 단일 Vulkan 프로세스(또는 Multi-GPU 2프로세스)이므로 `ttr_serverd` Unix 소켓 직렬화 대신 Direct In-Process(`DirectOutput` 단일 패스 언타일 유지)가 더 빠르다.
- **`tt-metal` 호환성**: 로컬 `v0.85.0-dev` 헤더는 `tt-raster` API와 호환 확인. 단, QuietBox2 KMD `2.9.0` / FW `19.14.0.0`과 불일치 시 `v0.81.1` 태그를 별도 체크아웃(`/home/ttuser/experiments/tt-metal-v081`)해 빌드.

---

## 2. CARLA 1.0 (UE 5.8) 팩트체크

- **배포판**: `CARLA_1.0.tar.gz` (~10–15 GB, 해제 ~30 GB) + `AdditionalMaps_1.0.tar.gz` (~6.8 GB) 또는 `carlasim/carla:1.0`. 1순위 타겟 맵은 **`Town04_Opt`** (VisionPilot 공식 검증 맵, `Town10HD_Opt` 대비 부하 크게 낮음).
- **`-quality-level=Low` 실제 기본값**: Lumen GI/Reflection과 RayTracing은 꺼져 있으나, **Nanite, VSM, TAA, Bloom(4), SSR(4), Aniso(4), OcclusionQueries, `R11G11B10F`**는 여전히 켜져 있음.
- **`r.Nanite=0`의 의미**: UE5는 쿠킹 시 모든 Nanite 메시에 전통적 삼각형 **Fallback Mesh**를 함께 저장하므로 `r.Nanite=0`으로 전환하면 컴퓨트 전용 Nanite가 꺼지고 Blackhole Tensix가 래스터화할 수 있는 일반 삼각형 경로로 바뀐다.
- **카메라 센서**: 모든 `sensor.camera.rgb`에 `enable_postprocess_effects='False'` 지정. 해상도 `1024×512`, `512×512`, `1024×1024` (256B 정렬 → CARLA #9747 회피). `listen_to_gbuffer()` 미지원.
- **ROS 2 네이티브**: `--ros2 --rmw=cyclonedds --ros-domain-id=0` 내장 (`ros2_ackermann_control` 직접 구독). **주의(#10259)**: CARLA 1.0 내장 CycloneDDS는 SharedMemory 없이 빌드되었으므로 `CYCLONEDDS_URI` XML에 `<SharedMemory>` 태그가 없어야 한다.

---

## 3. `tt-raster` 패치 우선순위 & 현실적 FPS 추정

### 3.1 패치 우선순위 (ROI 순)

| 순위 | 항목 | 요지 | 난이도 |
| :---: | --- | --- | :---: |
| **P0-1** | `0003-lavapipe-ue58-compat.patch` | `lvp_device.c`: `TTR_VK_DEVICE_TYPE=discrete` → `DISCRETE_GPU` 보고 + `memoryTypeCount=3` (`0x07`, `0x06`, `0x0F`) 노출 → UE 5.8 Bindless SEGFAULT 해결 | 극소 (~15 LOC) |
| **P0-2** | 샘플러/상태 거부 완화 | `lp_tensix.c`: `aniso > 1` / `min != mag` 수용, `R11G11B10F` RT 추가, `depth_only` + `Z32F_S8X24` 허용, 소량 `polygon_offset` 허용 | 소 (~80 LOC) |
| **P1-1** | **BC1~BC7 디코드 + 영속 GDDR6 캐시** | `util_format_unpack_rgba_8unorm_rect()`로 1회 디코드 후 `(base, w, h, mip)` 키로 영속 캐싱 → 텍스처 드로우 0% → 85%+ 오프로드 | 중 (~150 LOC) |
| **P1-2** | **텍스처 16→256 / 셰이더 캐시 64→512** | `TexDesc`/`MipTable` 확장 + `TTR_OP_TEX` 8-bit 슬롯 + 셰이더 캐시 해시맵화 | 중 (~200 LOC) |
| **P1-3** | **비균일 `LOAD_OP_LOAD` 프리로드** | 기존 컬러/깊이 타일을 `in_buf_` 프리로드(또는 GDDR6 FBO 상주)하여 Translucency/Sky/Post 패스 연속 체이닝 | 중 (~250 LOC) |
| **P2-1** | **MRT (`nr_cbufs=2..4`)** *(Path A 전용)* | Pass 2에서 `dx/dy` 즉석 유도로 Dest Slot 5, 6 해방 → GBuffer 0..3 패킹 (`FRAG_RESULT_DATA0..3`) | 대 (~600 LOC) |
| **P2-2** | **Chip 2 + Chip 3 2칩 분할** | 단일 프로세스 `TTR_LP_CHIPS=2` vs **CARLA 1.0 Native Multi-GPU 2프로세스** (Primary Chip 2 = 물리+VP 1캠, Secondary Chip 3 = AE 6캠) 비교 확정 | 소 (설정) |

### 3.2 현실적 FPS 추정 (`Town04_Opt`, Ryzen 7 9700X `LP_NUM_THREADS=8` + Blackhole Chip 2 & 3)

| 단계 | VisionPilot 단독 (`1024×512`) | VP(`1024×512`) + AE 6캠(`sensor_tick=0.5`) 동시 | 판정 |
| --- | --- | --- | --- |
| **Stage 0** (무튜닝 + P0 부트 패치) | 0.4 ~ 1.2 FPS | 0.15 ~ 0.4 FPS | 95%+ CPU 컴퓨트/폴백. 불가 |
| **Stage 1** (`Engine.ini` CVar + P0 + P1 BCn/256Tex, MRT 전) | 2.5 ~ 4.5 FPS | 1.2 ~ 2.2 FPS | Deferred BasePass CPU 잔류. 동기 디버깅용 |
| **Stage 2 (Path A)** (Stage 1 + P2-1 MRT + P1-3 + 2칩 분리) | **6 ~ 10 FPS** | **VP 5–8 FPS + AE 1.5–2 Hz** | 클로즈드루프 시연 진입 가능 |
| **Stage 3 (Path B)** (CARLA 1.0 `r.ForwardShading=1` 소스 재쿠킹 + P0~P1 + 2칩 분리) | **10 ~ 18 FPS** | **VP 10 Hz + AE 2 Hz 실시간** | **CES 1.0× 실시간 목표 달성 가능** |

---

## 4. 단계별 실행 계획 (Phase 2 착수 시 순서)

### Step 1. `tt-metal` + `tt-raster` + Mesa 26.3.0 (`lvp_device.c` 패치 포함) 빌드 및 Chip 2/3 검증
1. Ubuntu 24.04 빌드 툴체인 설치 (`clang-20`, `lld-20`, `llvm-20-dev`, `cmake`, `ninja-build`, `flex`, `bison`, `glslang-tools`, `libvulkan-dev`, `vulkan-tools`, `xvfb`, X11/XCB dev 패키지).
2. `~/.config/tt-raster/host.env` 작성 (`2,3` 전용).
3. `/home/ttuser/experiments/tt-metal` 릴리즈 빌드 (KMD/FW 충돌 시 `v0.81.1` 사용).
4. `/home/ttuser/experiments/tt-raster` 빌드 + `0003-lavapipe-ue58-compat.patch` 추가 후 `scripts/build_mesa.sh --llvm`.
5. `TT_VISIBLE_DEVICES=2,3 TTR_DISPATCH_CORE=worker`로 `probe_device`, `ttr_multichip --chips 2`, `vk_offscreen`, `vk_tex_test` 통과 및 Chip 0/1 무간섭 확인.

### Step 2. `CARLA 1.0` 확보, 헤드리스 부팅 및 `TTR_LP_DEBUG=1` 폴백 히스토그램 실측
1. `CARLA_1.0.tar.gz` + `AdditionalMaps_1.0.tar.gz` 설치 (`Town04_Opt`) 및 `carla-1.0` Python 휠 설치.
2. `VK_ICD_FILENAMES=$HOME/experiments/mesa-install-llvm/share/vulkan/icd.d/lvp_icd.x86_64.json`, `TTR_VK_DEVICE_TYPE=discrete`, `TTR_LP=tensix`, `TTR_LP_CHIPS=2`, `TTR_LP_DEBUG=1`, `TT_VISIBLE_DEVICES=2,3`, `TTR_DISPATCH_CORE=worker`, `LP_NUM_THREADS=8`로 `./CarlaUnreal.sh -RenderOffScreen -vulkan -nosound -AllowCPUDevices -quality-level=Low --ros2 --rmw=cyclonedds` 부팅.
3. **핵심 가설 2건 검증**:
   - 가설 1: `lvp_device.c` 패치로 UE 5.8 SM6 Bindless가 크래시 없이 부팅되고 `sensor.camera.rgb` PNG가 정상 리드백되는지.
   - 가설 2: `CarlaUnreal/Saved/Config/Linux/Engine.ini` (`chmod 444`)의 `r.Nanite=0`, `r.Shadow.Virtual.Enable=0`, `r.AllowOcclusionQueries=0`, `r.MaxAnisotropy=1`, `r.SceneColorFormat=4`가 Shipping 바이너리에 실제 반영되는지 (`grep "tensix:"` 폴백 히스토그램 집계).

### Step 3. `tt-raster` 패치 (P0-2, P1-1 BCn, P1-2 256Tex) + Path A(MRT) vs Path B(Forward `Town04_Opt` 재쿠킹) 분기 확정
- Step 2 실측 히스토그램을 근거로 Path A(P2-1 MRT + P1-3 `LOAD_OP_LOAD`) vs Path B(`r.ForwardShading=1` `Town04_Opt` 단독 쿠킹) 확정.
- 단일 프로세스 `TTR_LP_CHIPS=2` vs CARLA 1.0 Native Multi-GPU 2프로세스(Chip 2=VP, Chip 3=AE) 벤치마크 비교.

### Step 4. Closed-Loop 연결 (`CARLA 1.0` Chip 2+3 ↔ `VisionPilot` Chip 0 + `AutoE2E` Chip 1 + Autoware RViz)
- `Town04_Opt` (`vehicle.lincoln.mkz`, `role_name='hero'`, `ros2_ackermann_control='true'`) 스폰.
- 좌측 VisionPilot (`/carla/hero/main_cam/image` → `:20000` → `/carla/hero/ackermann_control_cmd`) + 우측 AutoE2E (6서라운드 `sensor_tick=0.5` + `Town04_Opt.xodr` 기반 맵/경로 → `:20001`).
- 초기 통합은 `fixed_delta_seconds=0.1` 동기 모드로 폐루프 정확성 검증 후 실측 FPS에 맞춰 실시간화.

---

## 5. `tt-raster` UE 5.8 Forward PBR 최적화 실측 결과 (2026-12-23, QuietBox2 Chip 2 & 3)

`ces-demo/demo-1/patches/tt-raster-ue58-blackhole.patch`에 통합된 12단계 핵심 최적화로 UE 5.8 Forward BasePass + Translucent BasePass 전체(도로, 3D PerlinNoise, 건물, 60대 차량, Octahedral SkyLightCubemap 반사, 차량 유리창)를 Blackhole Chip 2 & 3의 162–220개 Tensix 코어에서 **PSNR 54.02 dB (MAE 0.210/255)** 품질로 실시간 오프로드 달성:

### 5.1 핵심 최적화 요약
1. **비균일 깊이 타일 프리로드 (`TTR_OUT_PRELOAD_DEPTH`) + 읽기 전용 깊이 스킵 (`TTR_OUT_DEPTH_READONLY`) + 빈 타일 클리어 스킵 (`TTR_OUT_SKIP_EMPTY_FILL`)**: Z-Prepass 이후 `LOAD_OP_LOAD` Reverse-Z 깊이를 Blackhole Dest `kSlotZ`로 직접 프리로드하고 불필요한 깊이 PCIe 리드백(-33%) 및 빈 하늘 타일 재클리어 제거.
2. **무제한 Chunked In-L1 Visibility Buffer (TBDR Early-Z, `kVisMaxPages=64`, `kVisMaxRecords=2048`) + `RGBA16F` VisBuf 활성화 (`TTR_OUT_VISBUF_OK`)**: 수평선 원거리 차량 타일(1,000+ 마이크로 삼각형)에서도 Pass 3 포워드 셰이딩 폴백 없이 전량 2-Pass Early-Z 처리 (13,623 레코드 프레임 **17× 가속**).
3. **80 MiB Hybrid Persistent + Ephemeral GDDR6 텍스처 풀**: 정적 BCn/RGBA8/Cubemap/3D 텍스처는 64 MiB 영속 풀에 1회만 업로드, 동적 프레임 타겟(`cache_key==0`)은 16 MiB 임시 테일에 분리 → 멀티카메라 텍스처 업로드 **30× 가속** (`3.0 ms → 0.1 ms`).
4. **LPT(Longest-Processing-Time-First) VisBuf 가중 2칩/코어 스케줄러 + 영속 워커 스레드 풀**: 162타일 기준 2칩 162코어에 완벽 1타일/코어 분산 (기존 77코어 편중 해소, 커널 **2.1× 가속**).
5. **스파스 `__builtin_ctz` Active-Lane TMU + PoT Repeat 비트마스크 래핑 + 고속 Per-Vector Uniform-LOD Mipmap + `Rsq`/`Sqrt` JIT LREG 수정**: 죽은/가려진 픽셀의 GDDR6 NOC 읽기 및 Dest MMIO 완전 제거, 전 셰이더 100% 네이티브 `.ttinsn` JIT 달성 (Translucent 패스 **11× 가속**: `5.6 ms → 0.3–0.5 ms`, Opaque BasePass **5.4× 가속**: `31.7 ms → 5.9 ms`).
6. **UE 5.8 NIR/TGSI 컴파일러 파이프라인**: 동적 UBO 간접 Bindless 디스크립터(`SRVDescriptorHeap` 링버퍼 인덱스 무전문화 → 셰이더 캐시 적중률 **99.995%**), 호스트 Flat-SSA `GPUScene` 평가기, `sqrtFast`/`rsqrtFast`/`rcpFast` 네이티브 SFPU 치환, 1px 패딩 2D 슬라이스 3D 텍스처 아틀라스(`PerlinNoise3D`), `Octahedral` 2D 밉맵 큐브맵, `MUL+ADD→MAD` 퓨전, 다전략 Sethi-Ullman + 2-op Rematerialization + Dead-Input Hole-Filling 레지스터 할당기, 프레임별 `register_shader` 캐시(**12× 가속**).

### 5.2 `Town05_Opt` 60대 Dual-Ego 실측 벤치마크 (`TTR_ALLOW_ZPREPASS=0`, `TTR_IGNORE_WRITEONLY_STENCIL=1`)

| 해상도 (VP Front / AE Front) | 픽셀 배율 | 2-Cam 평균 | 7-Cam 평균 | 종합 FPS | 비고 |
| --- | :---: | :---: | :---: | :---: | --- |
| `384×192` / `384×204` (`fast`) | 1.0× | 96.1 ms | 227.7 ms | **8.17 FPS** | 기존 대비 풀 Blackhole PBR 오프로드 |
| `512×256` / `512×272` | 1.8× | 97.3 ms | 238.5 ms | **7.96 FPS** | +1.2 ms로 1.8× 화질 향상 |
| **`640×320` / `640×340` (`sharp`, 기본)** | **2.8×** | **102.0 ms** | **248.7 ms** | **7.62 FPS** | **+5.9 ms로 2.8× 초선명 부스 기본값** |
| `768×384` / `768×408` | 4.0× | 104.5 ms | 259.1 ms | **7.39 FPS** | Blackhole 커널 `5.9–6.5 ms` |
| `1280×640` (`LP_NUM_THREADS=4` 부스 CPU 공유) | 11.1× | **168.0 ms** (vs CPU 181.4 ms) | 376.4 ms | **4.77 FPS** (vs CPU 4.55) | **CPU 단독 대비 역전, PSNR 54.02 dB** |
| `1920×960` Full HD (`LP_NUM_THREADS=12`) | 25.0× | **189.9 ms** (vs CPU 190.1 ms) | 416.6 ms | 4.25 FPS | 12스레드 Ryzen 9700X AVX-512 대등 |

### 5.3 Round 2 추가 최적화 (Zero-Fallback, 16×16 Sub-Tile Split, Parallel `draw_llvm` VS, UE5 CVar)

| 최적화 단계 | 주요 구현 | 단독 `sharp` 2-Cam / 7-Cam (종합 FPS) | 라이브 4-Chip 부스 (`2560×1440`) |
| --- | --- | :---: | :---: |
| Round 1 기준 (`831c618`) | 80 MiB GDDR6 텍스처 풀, Chunked VisBuf, LPT, 100% JIT | 102.0 / 248.7 ms (**7.62 FPS**) | 210 / 355 ms (**3.86 FPS**) |
| Tier 1 (UE5 `Engine.ini` + `HZBOcclusion=2` + `LP_NUM_THREADS=8`) | `r.HZBOcclusion=2`로 측면 카메라 1,630개 H/W 오클루전 쿼리 제거, Bloom/EyeAdaptation/SkyLUT 경량화 (`Compute 1.69 → 0.66 ms`) | 98.2 / 209.4 ms (**8.30 FPS**) | — |
| Tier 2-4 (MOV-Compacting Allocator + 24-Sampler ISA) | `TTR_OP_TEX`/`V_OUT` 프래그멘테이션 즉시 `MOV` 컴팩션 + 3-op remat (레지스터 폴백 **10,938 → 0건**), `TTR_MAX_TEXTURES=24` (8 KiB 2-page mailbox, 폴백 **-63%**) | 98.6 / 212.8 ms | — |
| Tier 2-5 (`16×16` Sub-Tile H/V Split + 계층형 SFPU 스킵 + `TTR_FAST_MIP=1`) | 유휴 220 Blackhole 코어 전체 활용(정확한 per-face bbox 가중 2-way H/V 분할), `dst_reg` 빈 half/face/pair 1-사이클 스킵, 마스크드 Trilinear MMIO (**BasePass `6.8 → 3.1–3.8 ms`, 2× 가속**, `ttr_tex_bench` 1080p 16-layer **171.6 FPS / 10.42 Gpix/s**) | 92.7 / 192.7 ms (**8.87 FPS**) | — |
| **Tier 2-6 + Tier 1-3 (Parallel `draw_llvm` VS + 부스 스케줄링)** | `draw_pt_vsplit` `SEGMENT_SIZE=4096`/`MAP_SIZE=1024`, 영속 스핀-조건변수 워커 풀로 순수 VS 멀티스레드 병렬화 (`TTR_VS_THREADS=4..6`, `MAE=0.0001`), RViz2/Compare `nice -n 5` + `live_stream_node.py` 1600×900 직접 합성 | **91.5 / 189.3 ms (8.98 FPS, +17.8%)** | **193.5 / 299.2 ms (4.66 FPS, p50 5.27 FPS, +20.7%)** |

### 5.4 Round 3 — 20+ FPS 100% 순수 4-Chip Blackhole 돌파 (`2a055dc`, 2026-12-25)

단일 CARLA 프로세스 직렬화 및 호스트 CPU 스핀 병목 6건을 근본 해결하여 **외장 GPU 없이 100% 4-Chip Blackhole 실리콘 + 풀 `--postprocess` + `SkyAtmosphere` + `HZBOcclusion=2` + 48대 실시간 NPC + 2560×1440 RViz2** 환경에서 **20.04 FPS 평균 / 20.49 FPS 중앙값 (`5.2×` 누적 가속, VP/AE 드롭 0건)** 달성:

1. **Chip 0 & Chip 1 OpenMP 유휴 스핀 제거 (`ces_serve.sh`)**: `OMP_WAIT_POLICY=PASSIVE`, `GOMP_SPINCOUNT=0`, `OMP_NUM_THREADS=2` 적용 → 유휴 CPU **`536% → 0.0%`** (Zen 5 물리 5.4코어 회수).
2. **UE 5.8 + CARLA 1.0 소스 레벨 병목 제거 (`ue58-earlyz0-headless-ttraster.patch`, `carla-1.0-forward-shading-ttraster.patch`)**:
   - `RenderUtils.cpp`: `r.EarlyZPass=0` 시 강제 Z-Prepass 해제 (249 draws/cam → **0 draws**, Blackhole In-L1 2-Pass VisBuf로 깊이 처리).
   - `GameViewportClient.cpp`: `r.DisableMainViewportRendering=1` CVar 추가 (숨겨진 64×64 메인 뷰포트 완전 스킵, `SceneCapture2D` 유지).
   - `VulkanSubmission.cpp` + `CarlaEngine.cpp`: `ProcessInterruptQueueUntil` 및 `FCarlaEngine::OnPreTick` 동기 대기 100% 코어 busy-spin 제거 (`SleepNoStats(0.00025f)` + `!IsEngineExitRequested()`) → CARLA 2서버 합산 **200% CPU 회수** 및 즉시 정상 `SIGTERM` 종료.
3. **`tt-raster` Round 3 (`2a055dc`)**: **16-way `16×4` 스트립 서브타일 분할** (`uint16_t face_masks` + per-strip bbox pre-reject), 384 KiB(`kMaxTablePages=96`) 셰이더 JIT 테이블, 영속 80 MiB GDDR6 텍스처 풀 보존, C-API `catch(...)` 안전 경계, `LP_FRAME_SH_CACHE_SIZE=64`, 병렬 `draw_llvm` VS 임계값 `128→48` → Blackhole BasePass **`3.3–3.6 ms/frame`**, `ttr_tex_bench` 1080p 16-layer **`172.9 FPS (10.52 Gpix/s)`**.
4. **Dual-CARLA 병렬 칩 아키텍처 + 1-Frame 비동기 파이프라이닝 + Even/Odd 카메라 인터리빙 (`run_ces_phase2.sh`, `carla_closed_loop_player.py`, `ces_replay_node.py`)**:
   - **Chip 2**(`TT_VISIBLE_DEVICES=2`, `p150_mesh_graph_descriptor.textproto`, port `2000`, 코어 `0-2`, `LP=3, VS=3`): Ego #1 VisionPilot 전용 서버.
   - **Chip 3**(`TT_VISIBLE_DEVICES=3`, port `2010`, 코어 `3-5`, `LP=3, VS=3`): Ego #2 AutoE2E 전용 서버 + **짝수 틱 `AE front` / 홀수 틱 `5× surround` 1:1 인터리빙** (2-카메라 스파이크 완전 제거) + 서버별 격리 `HOME`으로 UE 5.8 `Engine.ini` 100% 로드.
   - **1-Frame Async Pipeline** (`world.tick(N+1)`을 `_wait_frame(N)`과 중첩) + **Zero-RPC 스냅샷 키네마틱스** + **백그라운드 SkyDome/JPEG/OpenDRIVE 퍼블리셔** + `ces_replay_node.py` `mtime_ns` 캐싱 + 누적 실시간 페이싱.

| 단계 | 구성 (Town05_Opt, 4-Chip Blackhole 라이브 부스 `2560×1440`) | 평균 지연 (`wall_ms`) | 평균 FPS | 중앙값 (`p50`) FPS | Chip 0 VP / Chip 1 AE |
| --- | --- | :---: | :---: | :---: | :---: |
| Round 1 (`831c618`) | 단일 CARLA 2-Chip, `sharp` | 259.0 ms | 3.86 FPS | — | VP 0 drop / AE 0 drop |
| Round 2 (`17da9fc`) | 단일 CARLA 2-Chip + Parallel VS + 16×16 Split | 223.6 ms | 4.47 FPS | 5.27 FPS | VP 0 drop / AE 0 drop |
| Round 3 (`crisp`, `512×256`) | Dual-CARLA (Chip 2+3) + UE5/CARLA 스핀제거 + 인터리빙 + 1-Frame 파이프라인 | 50.73 ms | 19.71 FPS | **20.58 FPS** | VP 8.4 ms (0 drop) / AE 495 ms (0 drop) |
| **Round 3 최종 (`fast`, `384×192`, 기본)** | **Dual-CARLA 3+3+2 전용코어 (`LP=3, VS=3`) + 풀 `--postprocess` + 48 NPC** | **49.91 ms** | **20.04 FPS** | **20.49 FPS** (min 36.0 ms / **27.8 FPS**) | **VP 8.5 ms (`0.068 m` err, 0 drop) / AE 492.5 ms (`0.080 m` err, 0 drop)** |

### 5.5 Round 4 — 풀 Blackhole GPU 파이프라인 Steps 1→5 (`tt-raster` `de46cac`, 2027-01-01)

`lavapipe`/`llvmpipe` CPU 병목을 단계적으로 완전히 대체할 수 있는 **5단계 풀 Blackhole GPU 파이프라인**을 구축하고 실제 Blackhole Chip 2 실리콘(110 Tensix 코어)에서 전 단계 비트 정확성 및 실측 성능을 검증 완료:

| 단계 | 핵심 구현 (`tt-raster` `de46cac`) | Blackhole Chip 2 실측 결과 |
| :---: | --- | --- |
| **Step 1** | **110-코어 범용 Compute Shader 엔진 (`ttr_compute_dispatch`)** + UE 5.8 HDR `R11G11B10F` 텍스처 / RGB-only `color_mask` / `UADD·UMUL·UMAD` 오프로드 (`cs_reader/compute/writer.cpp`, 512 KiB/코어 L0 캐시, 128B NOC 버스트, `lp_state_cs.c` `TTR_CS=1` 훅) | `ttr_compute_bench` **4/4 PASS**: 131K SAXPY **`0.519 ms`** (`err=0`), 2D HZB Min **`0.519 ms`** (`err=0`), 512p HDR Bloom **`2.269 ms`** (`diff_px=0`), GDDR6 2-Pass Chaining **`0.246 ms`** (`up=0.00, rd=0.00`); `ttr_tex_bench` **14/14 PASS** (`172.8 FPS / 10.52 Gpix/s`) |
| **Step 2** | **Zero-PCIe GDDR6 상주 프레임버퍼 & 멀티패스 체이닝 (`ttr_surface_*`)** + 110-코어 온칩 BRISC `surf_resolve.cpp` (RGBA8 / SRGB8 / RGBA16F→R11G11B10F / Depth→Shadow U16 직접 Morton 타일링, `TTR_RESIDENT_FBO=1` 지연 동기화) | `ttr_fbo_chain_test` **PASS**: 3-Pass (512² Shadow → 512×256 HDR Lit → Tonemap) 전체 **`1.89 ms` (`~529 FPS`)**, **`read_pcie = 0.00 ms`**, **`max_err = 0/255`** (131,072픽셀 100% 비트 일치) |
| **Step 3** | **110-코어 Blackhole Vertex Shader + 상주 GDDR6 VBO 파이프라인 (`ttr_buffer_*`, `ttr_frame_draw_vbo`)** + 자동 VEC4 로드/SOA 128B 버스트 스토어 + Sutherland-Hodgman Near-Plane 클리핑 (`lp_draw_arrays.c` `TTR_VS=1` 훅) | `ttr_vs_bench` **3/3 PASS**: 65K 정점/130K 삼각형 **`0.99 ms` VS (`66.2 Mverts/s`)**, 전체 **`14.6 ms` vs CPU `431.2 ms` (`29.6×` 가속)**, 262K 정점 **`3.78 ms` (`69.4 Mverts/s`, `up=0.00 ms`)**, Near-Plane 클리핑 포함 전 항목 **`max_err = 0/255`** |
| **Step 4** | **Deferred Shading Multi-Render-Target (`MRT`, 1..4 GBuffer)** (`ttr_frame_shader_mrt`, `ttr_frame_end_to_surfaces`) + 단일 지오메트리 셋업/비닝 공유 + RT별 Backward-Liveness DCE (명령 75% 제거) + 혼합 SDR/HDR RT | `ttr_mrt_test` **5/5 PASS**: 4-RT GBuffer (Albedo + Normal + MRAO + HDR `R11G11B10F` Emissive + Depth, `dce 20/80 instrs`, `read_pcie=0.00 ms`) → Deferred PBR Lighting **`0.83 ms`**, 최종 출력 **`max_err = 1/255`, `diff>2 = 0`** |
| **Step 5** | **네이티브 Blackhole Vulkan 1.3 ICD (`tt-vk`, `libvulkan_ttr.so` + `ttr_icd.x86_64.json`)** + 자체 SPIR-V→TTR 컴파일러(`spirv_to_ttr.cpp`, Linear-Scan 레지스터 할당기, Vertex/Fragment MRT/Compute 풀 지원, Mesa/`lavapipe`/Gallium 완전 우회) | `vulkaninfo --summary` **`Tenstorrent Blackhole (tt-vk Native ICD)` (`0x1e52:0xb140`, `DISCRETE_GPU`, Vulkan `1.3.275`)**; `ttr_vk_test` 실 GLSL 450→SPIR-V Compute **`1.10 ms` (`err=0`)** & 2-Pass 4-RT Deferred PBR vs `lavapipe` **`mean_err = 0.048/255`** (육안/픽셀 동일) |

### 5.6 Round 5 — UE 5.8 Mesa 훅 & Blackhole 실리콘 전면 최적화 (`tt-raster` `1b3ee7f`, 2027-01-01)

실제 CARLA 1.0 (UE 5.8) 실행 프로파일링에서 발견한 병목(병렬 BasePass 청크 조기 플러시, 비동기 동기화 스톨, `sh[14]` 1코어 테일 편중, 마이크로 삼각형 32-레인 웨이브 비효율, 텍스처/JIT 용량 한계, `Rand3DPCG16` FP32 오버플로)을 Mesa 패치(`0002`, `0003`) 및 Blackhole 커널/스케줄러 양쪽에서 해결하여 **BasePass 134/134 드로우 100% Blackhole 오프로드 · 32–34/34 100% 네이티브 JIT · 0 폴백** 달성:

#### 핵심 최적화 요약
1. **Mesa / Lavapipe UE 5.8 병렬 패스 & 선택적 비동기 배리어 훅 (`0002-llvmpipe-tensix-hooks.patch`, `0003-lavapipe-ue58-compat.patch`)**:
   - **`handle_write_timestamp2()` & `VK_RENDERING_SUSPENDING_BIT` 병합**: UE 5.8 RDG 프로파일러가 병렬 BasePass 청크(Chunk 1/2/3) 경계마다 삽입하는 `vkCmdWriteTimestamp2(BOTTOM_OF_PIPE)`와 `cso_unbind_context()`가 Blackhole 프레임을 Chunk 1(45 draws) 이후 조기 플러시해 나머지 Chunk 2·3(89 draws, BasePass의 70%)을 CPU `llvmpipe`로 강제 폴백시키던 구조적 병목 제거 → **3개 병렬 BasePass 청크 전체 단일 Blackhole 프레임 병합**.
   - **비동기 Blackhole 워커 (`TTR_ASYNC_FLUSH`, 기본 ON) + `barrier_touches_tensix_async()`**: `handle_end_rendering()` 직후 Blackhole 실행을 비동기 개시하고, `VK_CMD_PIPELINE_BARRIER2`에서는 전역 배리어 또는 Blackhole 타겟 이미지를 직접 참조하는 이미지 배리어만 대기(버퍼 전용/무관 이미지 배리어는 CPU `llvmpipe`만 완료하여 중첩 실행). `lp_setup_is_resource_referenced()`의 읽기/쓰기 마스크 정밀화로 공유 읽기 전용 텍스처 바인딩 시 불필요한 미드패스 플러시 제거.
   - 단일 워크그룹(`num_tasks == 1`) Compute 인라인 고속 경로, `draw_gen` 고속 스킵(`lp_tensix_begin_draw`), depth-less 2D 포스트패스(≤1920×1080) CPU AVX-512 유지.
2. **UE 5.8 NIR/TGSI 셰이더 컴파일러 & 호스트 드로우 고속화 (`lp_tensix.c`, `sp_tensix_shader.c`, `ttraster_capi.cpp`)**:
   - **`lower_ue_pcg_noise()`**: 32비트 래핑 `Rand3DPCG16` 노이즈(FP32 가수 오버플로로 보도블록 흰색 아티팩트 + 3,213 명령 초과 유발)를 오버플로 없는 5-op FP32 해시로 치환 → 정상 회색 콘크리트 질감 복구 + `3072` 명령 이내 수용.
   - **`strip_writeonly_ssbo_feedback()`**: 프래그먼트 출력/discard로 데이터플로가 없는 UE 5.8 `VirtualTextureFeedback` 쓰기 전용 SSBO 스토어/아토믹 제거.
   - **16-op 순수 ALU DAG 재계산 + Bottom-Up 최소 압력 스케줄러**: `peak=62..68` 레지스터 초과 UE 5.8 PBR 셰이더 전량 61레지스터 이내 구제.
   - **128 텍스처/프레임 + 퍼-밉 Zero-Copy Borrow + 4스레드 병렬 BCn 디코드 + 정적 `BGRA8` 스와즐 캐싱** (`p95` 120 ms 스트리밍 스톨 제거), 정점 보간 `per_tri_in`/`per_vert_in` 사전 분리 및 벌크 `memcpy`.
3. **Blackhole 실리콘 커널 & 멀티코어 스케줄러 (`compute.cpp`, `ckernel_sfpu_shader.h`, `multichip.cpp`, `tensix_renderer.cpp`, `shader_jit.cpp`, `writer.cpp`)**:
   - **Visibility-Buffer 동일 셰이더 32-Lane Wave Compaction (`raster_shade_compacted_wave`)**: 생존 픽셀이 희소한 마이크로 삼각형(`<= 20 px/wave`, `!uses_deriv`)을 동일 `prog_id` 단위로 32-레인 웨이브에 100% 하드웨어 SFPU 보간으로 패킹(sRGB8/RGBA16F 모두 지원) → `512×256` `sh=12` `rd` **`4.0 → 2.2 ms` (-45%)**.
   - **VisBuf+Compaction 비용 모델 & 공격적 `16×4` 스트립 아웃라이어 분할 (`multichip.cpp`)**: 대형 비밉맵 텍스처+미분(`sh[14]`) 편중 타일을 `16×4` 스트립 단위로 자동 분할 → 헤비 셰이더 `rd` **`9.8 → 4.5 ms` (2.2× 가속)**.
   - **128-텍스처 + 656 KiB (`kMaxTablePages=164`) 100%-JIT L1 레이아웃**: `kVisMaxPages=64`, `kTexCacheSlots=64`, `kTexDescPages=5` (총 L1 ~1,544 KiB ≤ 1,572,864 B), NCRISC 4 KiB 스택 `descs[128]` 제거(L0 캐시 `mbx` 직접 읽기), 256 MiB 영속 + 32 MiB 임시 GDDR6 풀(`tex_buf_` 재할당 전 `Finish` 동기화 + `surf_next_page_`/`tex_gddr_next_page_` 초기값 `kTexDescPages` 정합).
   - **Template-Patching `x1` JIT 캐시** (카메라 이동/UBO 상수 변경 시 `SFPLOADI` 즉시 패치 ~1 µs, 캐시 적중률 100%), `sh_uses_kill` 사전 계산(`bld: 2.8 → 1.8 ms`), `validate_shader()` 128비트 해시 캐싱(`sh: 5.34 → 0.11 ms/tick`).

#### CARLA 1.0 (UE 5.8) 실측 벤치마크 (`Town05_Opt`, 20 NPC, `LP=3, VS=3`, Blackhole Chip 3 단독, `TTR_ASYNC_FLUSH=1`)

| 해상도 | Pure CPU 기준 (`TTR_LP=0`) | 최적화 전 Blackhole | **최적화 후 Blackhole (`1b3ee7f`, 134/134 BasePass, 100% JIT)** | 개선폭 |
| :---: | :---: | :---: | :---: | :---: |
| **512×256** | `avg 42.10 / p50 41.51 ms` (**24.1 FPS**) | `avg 58.57 / p50 52.52 / p95 89.53 ms` (**19.0 FPS**) | **`avg 48.83 / p50 44.35 / p95 72.39 ms` (22.6 FPS)** (BasePass BH `8.1 ms`) | **기존 BH 대비 p50 +18.4% (`-8.2 ms`), p95 `-17.1 ms`**, 보도블록 흰색 아티팩트 해결 |
| **1024×512** | `avg 81.52 / p50 78.24 ms` (**12.8 FPS**) | `avg 86.52 / p50 77.61 ms` (**12.9 FPS**) | **`avg 74.19 / p50 69.88 / p95 96.73 ms` (14.3 FPS)** (BasePass BH `19.5 ms` vs CPU ~`48 ms`) | **Pure CPU 대비 p50 +12.0% (`-8.4 ms`) 역전** |
| **1280×720 (HD)** | `avg 117.23 / p50 110.87 / p95 151.96 ms` (**9.02 FPS**) | — | **`avg 95.78 / p50 92.26 / p95 118.58 ms` (10.84 FPS)** (BasePass BH `24.0 ms` vs CPU `58.5 ms`, **2.44× 가속**) | **Pure CPU 대비 p50 +20.2% / avg +22.4% (`-18.6 ms` p50, `-33.4 ms` p95)** |

#### 테스트 검증 요약
- `tt-raster` 호스트 테스트: **17/17 PASS** (`./scripts/test.sh`)
- `tt-raster` Blackhole Chip 3 실리콘 디바이스 테스트: `ttr_tex_bench` **14/14 PASS**, `ttr_fbo_chain_test` **PASS (`max_err=0/255`)**, `ttr_mrt_test` **5/5 PASS**, `ttr_vs_bench` **3/3 PASS**, `ttr_compute_bench` **4/4 PASS**, `ttr_shader_ops` **32/32 PASS**, `ttr_wave1_test` **7/7 PASS**, `ttr_wave2_test` 신규 sRGB/HDR/MIP/Deriv/Shadow/Array **10/12 PASS** (잔여 2건 `mip_txl_varying_*`는 `de46cac`부터 기존 스칼라-LOD 최적화로 인한 사전 존재 항목)
- Mesa 재빌드: `./scripts/build_mesa.sh --llvm` 정상 통과
- `tt-autoware` 테스트: **36/36 PASS** (`test_ces_demo.py` 19/19 + `test_phase2_carla.py` 17/17)




