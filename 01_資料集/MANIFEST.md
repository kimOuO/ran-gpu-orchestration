# MANIFEST：資料實際位置（不進 git）

資料集太大（合計超過 130 GB），repo 裡只放**捷徑（symlink）**指回原位置，原檔不搬、不改。
大小與檔案數在 2026-12-11 以 `nice -n 19 ionice -c3 du -sh` 量測。
**雜湊值（sha256）待補**：量測時卡 1 正在量實體層延遲，大量讀檔會干擾，等量測結束後再算。

原位置前綴 `S＝/home/mitlab/stress_test/kubeflow/standalone`。

## 原始流量／原始資料（`原始流量/`）

| 捷徑 | 原位置 | 大小 | 檔案數 | 內容 | 怎麼取得 |
|---|---|---|---|---|---|
| madrid_lte | S/paper/dataseet/madrid_lte | 80G | 27 | Madrid LTE 資料集（Fernández Pérez 等 WiNTECH'23）：ms_raw（parquet）、s_level（每秒彙總，含 uplink_II816_s.csv） | 公開下載（見原資料夾 SOURCE.md） |
| domino_5g | S/paper/dataseet/domino_5g | 343M | 29 | Domino 5G slot 級資料 | 公開下載 |
| milan_telecom_italia | S/paper/dataseet/milan_telecom_italia | 2.4G | 7 | Telecom Italia 米蘭 7 天（ODbL 1.0） | Dataverse doi:10.7910/DVN/EGZHFV |
| qoe_oran_sc | S/paper/dataseet/qoe_oran_sc | 856K | 4 | O-RAN SC QP xApp 範例 cells.csv＋視窗化 dataset.npz | O-RAN SC ric-app-qp |
| deepmimo | S/paper/dataseet/deepmimo | 689M | 137 | DeepMIMO city_0_newyork_3p5 原檔＋波束資料集 | deepmimo.net；`程式/ai/gen_deepmimo.py` |
| helios_traces | S/paper/dataseet/helios_traces | 363M | 63 | Helios 叢集紀錄（早期方案，保留） | 公開 |
| srs2bbox_itri | S/paper/dataseet/srs2bbox_itri | 372M | 1 | 工研院感知資料（另一工作線，保留） | 不公開 |
| 5G_110M流量_data.zip | S/paper/11實驗重新調整/資料集/5G_110M流量_data.zip | 351M | 1 | 5G 流量資料（壓縮檔） | — |
| 原始資料夾_README.md | （複製）S/paper/dataseet/README.md | — | — | 原資料夾說明 | — |

註：`S/paper/dataseet/` 與 `S/stage/` 之間是硬連結（同一份檔案）。`S/stage/` 是訓練 pod 掛載的 hostPath，**不能搬走**。

## 改後資料集（`改後資料集/`）

| 捷徑 | 原位置 | 大小 | 檔案數 | 內容 | 怎麼重新產生 |
|---|---|---|---|---|---|
| phy_madrid_1201b_LDPC | S/results/slotgc_1121/madrid_1201b | 1.1G | 60 | **目前主實驗（P214）用**：四窗 LDPC 排程檔 sched_*_main_c16.txt（時間 µs、碼塊數、SM） | `程式/madrid_phy/mk1201.py`、`mk1201b.py` |
| phy_madrid_1210_真實MCS | S/results/slotgc_1121/madrid_1210 | 392M | 19 | P232 甲：真實 MCS 版；sched、slot_*.npz、ue_*.npz、stats.json、報告_P232甲.md | `程式/madrid_phy/mk1210.py` |
| fullL1_Beaver28向量 | S/results/fullL1_1210/stage2/tv | 1.2G | 56 | Beaver 28 個上行向量（TV_bv_ul_mcsNN_*.h5），碼塊 28/28 核對通過 | `程式/fullL1_stage2/gentv_yaml.py`、`mk_tv_yaml.py`、`check28.py` |
| fullL1_stage1向量 | S/results/fullL1_1210/tv | 83M | 4 | TVnr_7304（上行 tv-28 級）、TVnr_3942（下行） | `程式/fullL1_stage1/gentv.py` |
| phy_domino_1127 | S/results/domino_1127 | 55M | 57 | Domino 5G 分析結果 | — |
| ai_beam_deepmimo | S/stage/deepmimo | 689M | 137 | 波束資料集 X (16000,2,64,64)、beam、split（BS 0） | `程式/ai/gen_deepmimo.py`（BS 1／2 待產生，需 GPU 主機） |
| ai_qoe_oransc | S/stage/qoe | 856K | 4 | QoE 資料（O-RAN SC，39 cell、4,610 視窗） | `程式/ai/prep_qoe.py` |
| ai_預訓練模型 | S/stage/ckpt_base | 7.1G | 18 | 預訓練權重（B11M 波束、Q150 QoE 等） | 見原資料夾 README.md |

## 未納入（需要時再加）

- `S/results/fullL1_1210/mcr/`（MATLAB Runtime R2023a，約 9.5 GB）、`pylib/`（aerial_mcore）、`src/`、`build86`：屬環境，見 `00_環境/README.md`。
- `S/stage/dl/`、`S/stage/pretrain/`：模型素材，非資料集。

## 待補

- [ ] 每個項目的 sha256（量測結束、主機安靜時再算）。
- [ ] 新版 Beaver 對齊流量表（規則一＋k）產生後加入。
- [ ] QoE 的 Madrid 重建資料、流量預測預訓練資料、DeepMIMO BS 1／BS 2 產生後加入。
