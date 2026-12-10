# 00_環境：實驗環境與安全規則

版本以 2026-12-11 唯讀指令（nvidia-smi、docker images、版本檔）查得。

## 一、硬體

| 項目 | 值 |
|---|---|
| GPU | 2 × NVIDIA A40（每張 84 SM、46,068 MiB、GDDR6） |
| **卡 1** | `GPU-29ffee3e-bee4-e341-917a-fe7e43e977af`，**nvidia-smi index 1**；上面常駐 nvidia-cuda-mps-server（uid 1000） |
| **卡 2** | `GPU-e9fe16dd-bd26-a8d1-6950-f0eac2e1dd84`，**nvidia-smi index 0** |
| Compute mode | Default（兩張；不要改） |
| CPU | 32 核 |
| 記憶體 | 125 GiB，**沒有 swap**、overcommit＝1（跑分析前一定加 `ulimit -v`） |
| 作業系統 | Linux 6.8.0-151-generic（x86_64） |
| 磁碟 | 根分割區 991 GB，剩約 210 GB（2026-12-11） |

注意：卡的「卡 1／卡 2」編號和 nvidia-smi index 相反，一律用 UUID 指定。

## 二、軟體

| 項目 | 版本／位置 |
|---|---|
| GPU 驅動 | 570.211.01（CUDA 12.8）。Aerial 25-3 官方要求 575.57.08，A40 也不在官方支援清單，但 LDPC 與完整 L1 實測可跑 |
| 主實驗容器 | `pytorch/pytorch:2.1.0-cuda12.1-cudnn8-runtime`（訓練／推論 worker） |
| 實體層容器 | `nvcr.io/nvidia/aerial/aerial-cuda-accelerated-ran:25-3-cubb`（Aerial 25.3.2，容器內 Python 3.10.12） |
| cuPHY 建置 | 另開 `build86`，`-DCMAKE_CUDA_ARCHITECTURES=86-real`；cuMAC 在 sm_86 編不過，固定 sm_80（PUSCH／PDSCH 走的 cuPHY 全部 sm_86） |
| 測試向量產生 | MATLAB Runtime R2023a（裝在使用者目錄 `standalone/results/fullL1_1210/mcr/R2023a`，約 9.5 GB）＋aerial_mcore（`--target` 裝在 `fullL1_1210/pylib`）；容器內 `source mcr_env.sh` |
| LDPC 解碼器 | cuPHY LDPC（ldpc_slot_hp）：BG1、Z384、碼率 0.67、10 次迭代、SNR 10 |

## 三、GPU 分割

| 機制 | 說明 |
|---|---|
| MPS | 卡 1 上常駐 MPS server，**一次只服務一個 uid**；同跑實驗前確認各行程同時以 M+C 出現在 nvidia-smi |
| Green Context | 在 MPS client 內可用（會有警告）；Ampere 以 2 SM 為單位；**要求 84 SM 實際只分到 80 SM** |
| 時脈 | 未鎖（實測變動 1–4%）；**不准鎖** |

## 四、安全規則（一定要遵守）

- 不用 sudo；不繞過權限。
- 不改 GPU 驅動、MPS 設定、compute mode、時脈或功率上限；不碰 Kubernetes。
- **不下任何 MPS daemon 指令**（nvidia-cuda-mps-control）。Aerial 的 `measure.py` 會下 MPS 指令並改時脈，不准用，改用原生指令。
- 量實體層延遲時主機要安靜：用 `nice -n 19` 與 `ulimit -v 8000000`，不跑重分析、不轉簡報圖（soffice）。11-19 的 0.14% 超時就是主機忙碌造成。
- 長時間工作用 `setsid nohup … < /dev/null` 啟動；只用確切 PID 停自己的行程；不 `docker stop/kill` 別人的容器。
- 不 pull 映像；`docker build` 衍生映像要先經使用者同意。
- 量 GPU 時建鎖檔（例如 `p232_gpu.measuring`），結束刪除；其他工作看到鎖檔就不做大量 I/O。
- 跑中的實驗用到的檔案不改，改用新版本檔。
- 調整用與評估用資料嚴格分開；種子 2–4 保留給評估。
