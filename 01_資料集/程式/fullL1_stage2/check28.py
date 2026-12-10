# 28 個 TV 的 tb_pars 對 Beaver 表 4（MCS、調變、碼率、碼塊數、Rate=TBS/0.5ms）。在容器內執行（h5py）。
import h5py, json, sys
sys.path.insert(0, "/home/mitlab/stress_test/kubeflow/standalone/results/phyload_1119")
BV = {  # tv: (MCS, code rate, code blocks, Rate Gbps, Compute us/cell)  ← Beaver 表 4 逐字
1:(0,0.117,11,0.080,62.4),2:(1,0.188,17,0.129,67.1),3:(2,0.301,13,0.205,51.0),4:(3,0.438,18,0.295,49.3),5:(4,0.588,24,0.402,48.3),
6:(5,0.369,30,0.500,77.8),7:(6,0.424,35,0.574,71.1),8:(7,0.479,39,0.656,72.8),9:(8,0.540,44,0.738,74.4),10:(9,0.602,49,0.819,69.0),11:(10,0.643,52,0.869,71.3),
12:(11,0.455,56,0.934,93.5),13:(12,0.505,62,1.033,95.6),14:(13,0.554,69,1.147,93.4),15:(14,0.602,74,1.246,93.4),16:(15,0.650,80,1.344,93.8),17:(16,0.702,86,1.442,88.3),
18:(17,0.754,92,1.541,86.7),19:(18,0.803,98,1.639,83.1),20:(19,0.853,104,1.737,79.1),21:(20,0.667,107,1.803,113.5),22:(21,0.694,113,1.902,111.0),23:(22,0.736,119,1.999,107.3),
24:(23,0.778,125,2.098,106.4),25:(24,0.821,133,2.230,100.9),26:(25,0.864,141,2.360,98.9),27:(26,0.895,144,2.426,94.1),28:(27,0.926,152,2.556,79.3)}
D = "/home/mitlab/stress_test/kubeflow/standalone/results/fullL1_1210/stage2/tv/GPU_test_input/"
rows = []
for tv in range(1, 29):
    m = tv - 1; f = h5py.File(D + f"TV_bv_ul_mcs{m:02d}_PUSCH_gNB_CUPHY_s0p0.h5", "r")
    t = f["tb_pars"][()]; g = f["gnb_pars"][()]; u = f["ueGrp_pars"][()]
    r = dict(tv=tv, mcs=int(t["mcsIndex"][0]), table=int(t["mcsTableIndex"][0]), qm=int(t["qamModOrder"][0]), R=int(t["targetCodeRate"][0]) / 10240,
             tbs_bits=int(t["nTbByte"][0]) * 8, ncb=int(t["nCb"][0]), layers=int(t["numLayers"][0]), nsym=int(t["numSym"][0]), nprb=int(u["nPrb"][0]), nrx=int(g["nRx"][0]),
             dmrs_bmsk=int(t["dmrsSymLocBmsk"][0]), cdm=int(t["numDmrsCdmGrpsNoData"][0]))
    b = BV[tv]; r.update(bv_mcs=b[0], bv_R=b[1], bv_cb=b[2], bv_rate=b[3], bv_compute=b[4], rate_gbps=r["tbs_bits"] / 0.5e-3 / 1e9)
    r["cb_match"] = r["ncb"] == b[2]; r["R_match"] = abs(round(r["R"], 3) - b[1]) < 0.0015; r["rate_match"] = abs(round(r["rate_gbps"], 3) - b[3]) <= 0.001
    rows.append(r)
json.dump(rows, open(sys.argv[1], "w"), indent=1)
for r in rows: print(r["tv"], r["mcs"], r["qm"], round(r["R"], 4), r["bv_R"], r["ncb"], r["bv_cb"], r["cb_match"], r["tbs_bits"], round(r["rate_gbps"], 3), r["bv_rate"], r["rate_match"], r["layers"], r["nsym"], r["nprb"], r["nrx"], r["table"])
print("all cb match:", all(r["cb_match"] for r in rows), "R:", all(r["R_match"] for r in rows), "rate:", all(r["rate_match"] for r in rows))
