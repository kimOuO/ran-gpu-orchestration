# 實驗用資料集彙整（2026-10-30 建；硬連結，不占額外空間）

原始檔仍在 `standalone/stage/` 與 `standalone/traces/`，**不能搬走**：`stage/` 是 hostPath PV（PVC `sa-stage`）掛進每個訓練 pod 的 `/stage`，搬走會讓進行中與後續的實驗讀不到資料。本目錄以硬連結（同一 inode）提供同一份檔案，改任一邊兩邊同步；刪本目錄不影響原檔。

| 目錄 | 內容 | 來源 | 用途 |
|---|---|---|---|
| srs2bbox_itri/ | training_dataset.npy（737 筆 CSI；原廠 z-score 前處理後） | 工研院 6G 感知實測資料（plan2） | 無線感知定位家族（srs2bbox 四階） |
| deepmimo/ | dataset.npz（波束 X／beam／pilot_mask／split）、raw/（DeepMIMO city_0_newyork_3p5 場景原檔） | DeepMIMO | 波束預測（beam_cnn）、通道估測（ch_tf）家族 |
| qoe_oran_sc/ | cells.csv（5,000 列、39 cell）、dataset.npz（4,610 視窗）、prep_qoe.py、SOURCE.md | O-RAN SC ric-app-qp（QoE Predictor xApp）[92]；模型結構依 aimlfw-dep QoE 範例 [9] | QoE 家族（第四家族）；第二層推論服務之一 |
| helios_traces/ | helios_raw/（Helios 叢集紀錄）、helios_{venus,saturn}_n24_c2_r*_s*.json（縮放到兩卡的重播序列） | Helios, SC 2021 [42] | 軌跡重播型態（B 方案已取消執行，保留供參） |
| milan_telecom_italia/ | 10-30 自使用者下載的 dataverse_files.zip（592 MB，下載中斷、無中央目錄）逐項解出並核 CRC：11-04、05、06、08、09、10 六天完整（大小與 Dataverse 清單一致）；11-07 由使用者 10-30 12:11 單檔補傳（373,036,285 bytes，核過）。七天齊：平日 04–08、週末 09–10 | Barlacchi et al., Sci. Data 2015 [96]，doi:10.7910/DVN/EGZHFV，ODbL 1.0，須附「from BigDataChallenge contest」連結 | 第二層推論請求率日曲線（make_diurnal_profile.py） |

不收錄：`stage/dl/`（4.4 GB，平台下載的基底模型與映像素材）、`stage/pretrain/`（srs2bbox 四階預訓練權重）——屬模型檔，非資料集。
