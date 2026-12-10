# P232 乙二：產生 Beaver 上行家族（4T4R4L、273 PRB、14 符元、mcsTable=1、MCS 0–27、1 UE）的 runSim yaml。
# 欄位照 testCompGenTV_pusch.m 的 TC 7304 列（含 N_ID_CELL=0，見該檔第 2117–2121 行；只改 mcsIndex 與 seed）；SNR 不設＝cfgChan 預設 40 dB（perf 慣例 snrdb40）。
import sys, os
out = sys.argv[1]; mcss = [int(x) for x in sys.argv[2:]] or list(range(28))
for m in mcss:
    y = f"""testAlloc: {{dl: 0.0, ul: 1.0, ssb: 0.0, pdcch: 0.0, pdsch: 0.0, csirs: 0.0, prach: 0.0,
  pucch: 0.0, pusch: 1.0, srs: 0.0}}
carrier:
  Nant_gNB: 4.0
  N_FhPort_UL: 4.0
  dmrsTypeAPos: 2.0
  N_ID_CELL: 0.0
pusch:
- pduBitmap: 1.0
  BWPSize: 273.0
  BWPStart: 0.0
  RNTI: 35.0
  mcsIndex: {m}.0
  mcsTable: 1.0
  rvIndex: 0.0
  dataScramblingId: 21.0
  nrOfLayers: 4.0
  portIdx: [0.0, 1.0, 2.0, 3.0]
  DmrsSymbPos: [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
  DmrsScramblingId: 13.0
  SCID: 0.0
  numDmrsCdmGrpsNoData: 2.0
  rbStart: 0.0
  rbSize: 273.0
  StartSymbolIndex: 0.0
  NrOfSymbols: 14.0
  seed: {7304 if m == 27 else 9000 + m}.0
SimCtrl:
  N_frame: 1.0
  N_slot_run: 1.0
  genTV:
    slotIdx: [0.0]
"""
    p = os.path.join(out, f"bv_ul_mcs{m:02d}.yaml")
    if os.path.exists(p): sys.exit("exists " + p)
    open(p, "w").write(y)
print("ok", len(mcss))
