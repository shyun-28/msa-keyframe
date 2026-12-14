# A Minimal Subset Approach for Informed Keyframe Sampling in Large-Scale SLAM — Project Page

공간지능특론 프로젝트 페이지 (정석환 · 윤승희)

원 논문: N. Stathoulopoulos, C. Kanellakis, G. Nikolakopoulos, "A Minimal Subset Approach for Informed Keyframe Sampling in Large-Scale SLAM," IEEE RA-L, vol. 11, no. 1, pp. 738–745, 2026.

- `index.html` — 프로젝트 페이지 (정적 HTML, 빌드 불필요)
- `assets/` — 그림 및 데이터셋 예시 이미지 (KITTI, DiTer)
- `msa_slam/`, `run.py`, `configs/` — Code Demo 파이프라인

## Code Demo: Front-end / MSA / Back-end

```
LiDAR scan ─▶ FRONT-END (교체 가능) ─▶ KEYFRAME SAMPLING (고정) ─▶ BACK-END (교체 가능)
              KISS-ICP 오도메트리        MSA (공식 코드)              6. OverlapTransformer 장소 인식
                                         비교: all / fixed / entropy   7. small_gicp 루프 검증
                                               / spaciousness          8. GTSAM iSAM2 포즈 그래프 최적화
```

| 모듈 | 파일 | 구현 |
|---|---|---|
| Front-end | [msa_slam/frontend.py](msa_slam/frontend.py) | `Frontend` 인터페이스, `KissICPFrontend`, `GicpOdometryFrontend`(스캔 간 GICP, 듬성한 스캔용) |
| Descriptor | [msa_slam/descriptors.py](msa_slam/descriptors.py) | OverlapTransformer (저자 공개 KITTI 가중치), Scan Context (공식 opt-key `SC_Handler`와 같은 설정 · 같은 출력, 벡터화) |
| Keyframe Sampling | [msa_slam/sampling.py](msa_slam/sampling.py) | 공식 [opt-key](https://github.com/LTU-RAI/opt-key) 코드 호출 (`RMIP_Online`, `FixedDistanceOnline`, `EntropyOnline`, `SpaciousnessOnline`), `all` = w/o MSA |
| Back-end | [msa_slam/backend.py](msa_slam/backend.py) | `Backend` 인터페이스, `LoopClosureBackend` |
| 평가 | [msa_slam/metrics.py](msa_slam/metrics.py) | ATE, PR/F1-max (공식 평가식), 루프 정확도 |

공식 opt-key 코드는 키프레임 샘플링과 PR 평가만 제공하고, GT 포즈를 입력으로 씁니다. 여기서는 그 앞에 KISS-ICP 오도메트리를, 뒤에 루프 검증과 iSAM2를 붙여서 SLAM 전체에서 비교합니다.

### 설치

```bash
git submodule update --init          # third_party/opt-key (MIT), third_party/OverlapTransformer (GPL-3)
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
# OverlapTransformer KITTI 가중치 (README of haomo-ai/OverlapTransformer)
mkdir -p weights && curl -L -o weights/pretrained_overlap_transformer.pth.tar \
  "https://drive.usercontent.google.com/download?id=1FNrx9pcDa9NF7z8CFtuTWyauNkeSEFW4&export=download&confirm=t"
```

데이터: KITTI odometry (`dataset/sequences/00/velodyne`, `dataset/poses/00.txt`). 경로는 [configs/kitti00.yaml](configs/kitti00.yaml)의 `dataset.root`.

다른 데이터셋 (Try It Yourself 바로가기는 [configs/demo_datasets.yaml](configs/demo_datasets.yaml)):

| 데이터셋 | 준비 | Front-end | 비고 |
|---|---|---|---|
| DiTer (야지, 4족 로봇) | `curl -L -o diter.torrent https://academictorrents.com/download/c604afddbe24fff0b873acbed370ff89df0c1614.torrent`<br>`python3 tools/fetch_diter.py /HDD/DiTer --torrent diter.torrent` | GICP | ROS bag(755 GB)은 받지 않고 시퀀스별 스캔 · 포즈만 받음(0.5 GB, 6개 시퀀스). 이 스캔은 저자들이 고른 SLAM 키프레임(약 1 m 간격)이라 KISS-ICP는 8~33 m 드리프트, 스캔 간 GICP는 0.2~9 m. CC BY-NC-SA 4.0 |
| SeePerSea (수면) | `python3 tools/prepare_seepersea.py <SeePerSea>/target_folder/separate /HDD/SeePerSea/msa_ready` | KISS-ICP | 정답 궤적은 GPS를 보간해 만듦(방향 없음 → R. ATE 의미 없음). 스캔당 점이 40~60개라 오도메트리 · 장소 인식이 동작하지 않는 한계 사례 |

### 실행

```bash
.venv/bin/python run.py --config configs/kitti00.yaml                        # 설정 파일의 모든 방법
.venv/bin/python run.py --config configs/kitti00.yaml --methods all msa      # w/o MSA vs w/ MSA
.venv/bin/python run.py --config configs/kitti00.yaml --max-frames 1000      # 앞부분만 빠르게
```

1단계(KISS-ICP + 디스크립터)는 모든 방법이 공유하므로 `results/<seq>_<n>/stage1_cache.npz`에 한 번만 계산해 둡니다. 2단계에서 각 방법이 프레임을 순서대로 받아 온라인으로 키프레임을 고르고, 고른 프레임만 Back-end로 갑니다.

### 프로젝트 페이지에서 시연 (Try It Yourself)

서버를 띄우는 방법은 두 가지입니다.

```bash
.venv/bin/python server.py          # 로컬: http://localhost:8000, 이 PC의 브라우저에서만
tools/public_demo.sh                # 공개: GitHub Pages 페이지(https://shyun-28.github.io/msa-keyframe/)에서 실행 가능
tools/public_demo.sh status         #       상태 확인
tools/public_demo.sh stop           #       끄기
```

`tools/public_demo.sh`는 `server.py --public`과 Cloudflare 무료 터널(`cloudflared`, `~/.local/bin`)을 백그라운드로 띄우고, 받은 `https://<임의>.trycloudflare.com` 주소를 `demo-server.json`에 적어 `main`에 push합니다. Pages 페이지는 이 파일에서 서버 주소를 읽습니다(반영까지 약 1분). 무료 터널은 켤 때마다 주소가 바뀌고, PC를 재부팅하면 서버와 터널이 모두 꺼집니다. 로그는 `results/public_demo/`에 있습니다.

데이터를 고르는 방법은 두 가지입니다. 스캔은 `.bin`(KITTI 형식) 또는 `.pcd`이고, 파일 이름 순서를 시간 순서로 봅니다.
- **서버 PC의 데이터**: 서버가 돌고 있는 PC의 스캔 폴더를 서버가 디스크에서 바로 읽습니다(업로드 없음). [configs/demo_datasets.yaml](configs/demo_datasets.yaml)의 KITTI · DiTer · SeePerSea 폴더가 바로가기로 나오고, 로컬 모드에서는 다른 폴더도 경로 입력이나 폴더 탐색창으로 고릅니다. KITTI 구조(`sequences/<seq>/velodyne`)면 `poses/<seq>.txt`와 `calib.txt`를 자동으로 붙이고, 1단계 결과는 `results/local_cache/`에 폴더별로 저장해 다시 실행할 때 씁니다(KITTI 00은 `run.py`가 만든 캐시를 씀).
- **파일 업로드**: 브라우저에서 스캔 폴더를 끌어다 놓아 서버로 보냅니다. 다른 PC에서 자기 데이터로 돌릴 때 씁니다.
`poses.txt`(KITTI 형식, 스캔당 한 줄)를 함께 넣으면 t. ATE · R. ATE · F1-max까지 계산하고, `calib.txt`에 `Tr:`가 있으면 KITTI처럼 카메라 → LiDAR 좌표로 바꿉니다.
페이지는 한 번에 1.7 GB(KITTI 약 900개)까지만 올립니다. 이보다 많이 고르면 앞부분만 올리는데, 이 PC의 Chrome에서 업로드한 데이터가 탭 메모리에 쌓여 약 2 GB에서 페이지가 멈췄기 때문입니다. 더 긴 시퀀스는 서버 PC의 데이터로 돌리세요.
업로드는 `results/uploads/`, 결과는 `results/demo/`에 저장되고, 마지막 업로드나 실행 요청 후 1시간이 지나면 지웁니다(`--clean`은 시작할 때 전부 지움). 파일로 연 페이지(`file://`)에서는 실행 버튼이 꺼져 있습니다.

**공개 모드(`--public`)의 제한**: 인터넷에 노출되므로 로컬 모드보다 좁게 엽니다.

| 항목 | 로컬 | 공개 |
|---|---|---|
| 서버 PC의 폴더 | 어디든 | `demo_datasets.yaml`의 데이터셋 폴더 안만 |
| 업로드 | 제한 없음 | 파일당 64 MB, 실행당 2 GB · 6,002개, 전체 20 GB, 디스크 여유 20 GB 미만이면 거부 |
| 호출할 수 있는 페이지 | 같은 주소(localhost)만 | 같은 주소 + `https://shyun-28.github.io` (CORS) |
| 대기열 | 3개까지 (실행 중 포함) | 같음 |

두 모드 모두 다른 사이트에서 보낸 요청은 거부하고, 로컬 모드는 `Host`가 localhost가 아니면 거부합니다(DNS 리바인딩 방지).

결과: `results/<seq>_<n>/summary.md`(비교표), `trajectories.png`, 방법별 `metrics.json`, `poses_opt.txt`(KITTI 형식), `keyframes.txt`, `loops.json`.

지표:
- **Memory raw**: 키프레임 원본 스캔 크기 합 (지도에 스캔을 저장할 때). **Memory back-end**: 실제로 보관한 디스크립터 + 0.5 m 다운샘플 스캔.
- **Time**: 키프레임 샘플링 + Back-end(장소 인식, 검증, PGO). 1단계 시간은 공통이라 제외. MSA는 샘플링(opt-key, CPU)이 Time의 대부분을 차지하고, Back-end만 보면 키프레임이 적어 All frames보다 훨씬 빠릅니다(아래 표의 Sampling · Back-end 열).
- **F1-max**: 모든 프레임이 키프레임 지도에 질의 (공식 평가식, δ = 3 m). 공식 코드와 달리 후보를 GT 위치로 좁히지 않고 디스크립터만으로 전체에서 찾습니다.
- **ATE**: 모든 프레임 궤적 (키프레임 아닌 프레임은 직전 키프레임 + 오도메트리), SE(3) 정렬 후 RMSE. **ATE impr.** = KISS-ICP 대비 개선율(논문의 t. ATE).
- **R. ATE impr.**: 같은 정렬 후 프레임별 회전각 오차의 RMSE(°)가 KISS-ICP 대비 줄어든 비율(논문의 R. ATE). 아래 결과 표는 이 지표를 넣기 전에 만든 것이라 R. ATE 열이 없습니다. SeePerSea는 정답 방향이 GPS 이동 방향이라 계산하지 않습니다.
- **Loop prec.**: 채택한 루프 중 상대 포즈가 GT와 δ(3 m) 이내로 맞는 비율. KITTI GT가 일부 재방문 지점에서 ~2.5 m 어긋나 있어서(GT 상대 포즈에서 시작한 GICP가 우리 루프 결과로 수렴) 1 m 기준은 맞는 루프도 틀렸다고 셉니다.

### 결과: KITTI 00 (4,541 프레임, CPU)

| Method | Keyframes | Memory raw (MB) | Sampling (s) | Back-end (s) | Loops | F1-max | ATE (m) | ATE impr. (%) |
|---|---|---|---|---|---|---|---|---|
| all (w/o MSA) | 4541 | 8827 | 0.0 | 36.2 | 824 | 0.952 | 0.89 | 74.6 |
| **msa** | **962** | **1869** | 62.3 | **3.6** | 148 | 0.917 | 0.88 | 74.9 |
| fixed_1 | 2717 | 5280 | 0.2 | 13.4 | 514 | 0.948 | 0.88 | 74.8 |
| fixed_2 | 1541 | 2994 | 0.2 | 6.2 | 282 | 0.934 | 0.87 | 75.2 |
| entropy | 1722 | 3342 | 127.4 | 9.7 | 309 | 0.920 | 0.87 | 75.0 |
| spaciousness | 1183 | 2300 | 53.6 | 5.2 | 202 | 0.914 | 0.89 | 74.6 |

1단계: KISS-ICP 55.9 s, OverlapTransformer 272.7 s(CPU). KISS-ICP만 쓴 ATE는 3.50 m. 채택된 루프는 모든 방법에서 GT와 3 m 이내.

### 결과: KITTI 00, Scan Context (`configs/kitti00_sc.yaml`)

논문은 OverlapTransformer와 Scan Context 두 디스크립터로 MSA를 평가합니다. Scan Context는 20×60(고리 × 부채꼴) 행렬이고, 유사도는 부채꼴 60칸을 돌려 가며 잰 코사인 유사도의 최댓값, 루프 후보 기준은 논문의 0.8입니다.

| Method | Keyframes | Memory raw (MB) | Sampling (s) | Back-end (s) | Loops | F1-max | ATE (m) | ATE impr. (%) |
|---|---|---|---|---|---|---|---|---|
| all (w/o MSA) | 4541 | 8827 | 0.0 | 236.7 | 731 | 0.967 | 0.89 | 74.5 |
| **msa** | **999** | **1942** | 90.1 | **8.0** | 116 | 0.937 | 0.89 | 74.6 |
| fixed_1 | 2717 | 5280 | 0.6 | 69.6 | 466 | 0.959 | 0.89 | 74.6 |
| fixed_2 | 1541 | 2994 | 0.4 | 18.2 | 249 | 0.957 | 0.89 | 74.7 |
| entropy | 1722 | 3342 | 79.3 | 23.9 | 250 | 0.925 | 0.89 | 74.6 |
| spaciousness | 1183 | 2300 | 52.9 | 12.2 | 160 | 0.936 | 0.90 | 74.3 |

Scan Context는 비교할 때 방향을 60번 돌려 보므로 Back-end가 OverlapTransformer보다 느리고(all: 36 s → 237 s), 그만큼 키프레임을 줄인 MSA의 Back-end 절감(237 s → 8 s)이 커집니다.
