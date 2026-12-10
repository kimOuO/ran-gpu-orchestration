#!/bin/bash
# build_ldpc_hp.sh（11-28 階段 1j）：編譯 ldpc_slot_hp（ldpc_slot 的複本＋最高優先序 stream；由 eu/build_ldpc_eu.sh 改寫，不含 libsmctrl）。不經 cmake、不碰 Aerial 建置目錄（唯讀掛載），輸出到 slotgc_1121/eu/bin/。
# 在 Aerial 映像內以 uid 1000、不掛 GPU、nice -n 19 編譯；編譯旗標與連結參數照 build.x86_64/build.ninja 的 ldpc_slot 目標（另把 -Werror 拿掉，因為 libsmctrl.c 是外部 C 程式另行編譯）。
# libsmctrl.c 用原樣（external_1127/libsmctrl，ecrts25-ae 分支 85c0b37），不加 LIBSMCTRL_WRAPPER／LIBSMCTRL_STATIC：直接在本行程註冊送出回呼。
# 用法：主機上執行 eu/build_ldpc_eu.sh（它自己起容器）。
set -e
S=/home/mitlab/stress_test/kubeflow/standalone/results/slotgc_1121; C=/home/mitlab/stress_test/kubeflow/standalone/results/cuphy_a40_1119; L=/home/mitlab/stress_test/kubeflow/standalone/external_1127/libsmctrl
if [ "$1" != inside ]; then
  mkdir -p $S/v2/hp/bin $S/v2/hp/obj
  echo "== $(date '+%F %T') build start"
  docker run --rm --name hp_build --cpuset-cpus 30-31 --user 1000 -e HOME=/tmp -v $C/src/a_25.3.2:/opt/nvidia/cuBB:ro -v $S/v2/hp:/eu --entrypoint /bin/bash \
    nvcr.io/nvidia/aerial/aerial-cuda-accelerated-ran:25-3-cubb -c 'nice -n 19 bash /eu/build_ldpc_hp.sh inside'
  echo "== $(date '+%F %T') build end"; ls -la $S/v2/hp/bin; exit 0
fi
# ---- 容器內 ----
set -x
B=/opt/nvidia/cuBB/build.x86_64; EX=/opt/nvidia/cuBB/cuPHY/examples; OD=$B/cuPHY/examples/ldpc_slot/CMakeFiles/ldpc_slot.dir; GXX=/usr/local/gnu/bin/g++; GCC=$(dirname $GXX)/gcc; [ -x $GCC ] || GCC=gcc
DEF='-DAERIAL_METRICS -DAERIAL_SDK_VERSION="25-3-cubb" -DENABLE_20C -DENABLE_L2_SLT_RSP -DENABLE_SCHED_FIFO_ALL_RT -DFMT_SHARED -DNVIPC_FMTLOG_ENABLE -DSCF_FAPI_10_04 -DSCF_FAPI_10_04_SRS -DUSE_PUSCH_PER_UE_PREQ_NOISE_VAR=1'
INC="-I$EX/../nvlog/include -I$EX/common -I$EX/error_correction -I/usr/local/cuda/targets/x86_64-linux/include -I/opt/nvidia/cuBB/cuPHY/src/cuphy_hdf5 -I/usr/include/hdf5/serial -I/opt/nvidia/cuBB/cuPHY/src/cuphy -I/opt/nvidia/cuBB/cuPHY/nvlog/include -isystem /usr/local/cuda/include -isystem /usr/local/nvidia/mathdx/25.06/include -isystem /usr/local/nvidia/mathdx/25.06/external/cutlass/include"
FL="-O3 -DNDEBUG -std=gnu++20 -Wno-volatile -Wno-stringop-overread -Wno-attributes -Wno-deprecated-enum-enum-conversion -Werror=reorder"
STUB=$(dirname $(find /usr/local/cuda/ -name libcuda.so -path '*stubs*' 2>/dev/null | head -1))
$GXX $DEF $INC $FL -c /eu/ldpc_slot_hp.cpp -o /eu/obj/ldpc_slot_hp.o
# 其餘三個物件檔沿用既有建置（與 ldpc_slot 完全相同的測試向量產生器與 dummy.cu）
$GXX -O3 -DNDEBUG /eu/obj/ldpc_slot_hp.o $OD/__/error_correction/ldpc_decode_test_vec.cpp.o $OD/__/error_correction/ldpc_decode_test_vec_gen.cpp.o $OD/__/error_correction/dummy.cu.o \
  -o /eu/bin/ldpc_slot_hp -L/usr/local/cuda/targets/x86_64-linux/lib -L$STUB \
  -Wl,-rpath,/opt/nvidia/cuBB/build.x86_64/cuPHY/src/cuphy:/opt/nvidia/cuBB/build.x86_64/cuPHY/nvlog:/usr/local/lib:/usr/lib/x86_64-linux-gnu/hdf5/serial:/usr/local/cuda-12.9/targets/x86_64-linux/lib \
  $B/cuPHY/src/cuphy_hdf5/libcuphy_hdf5.a $B/cuPHY/src/cuphy/libcuphy.so -lcurand -lcuda -ldl $B/cuPHY/nvlog/libnvlog.so -lrt -pthread -lyaml -lfmtlog-shared /usr/local/lib/libfmt.so.10.2.1 \
  /usr/lib/x86_64-linux-gnu/libnvinfer.so -lyaml-cpp /usr/lib/x86_64-linux-gnu/hdf5/serial/libhdf5.so /usr/local/lib/libcrypto.so /usr/lib/x86_64-linux-gnu/libcurl.so /usr/lib/x86_64-linux-gnu/libpthread.a \
  /usr/lib/x86_64-linux-gnu/libsz.so /usr/local/lib/libz.so /usr/lib/x86_64-linux-gnu/libdl.a -lm /usr/local/cuda-12.9/targets/x86_64-linux/lib/libcudart.so -lcudadevrt -lcudart_static -lrt -lpthread -ldl
set +x
readelf -d /eu/bin/ldpc_slot_hp | grep -E "NEEDED|RPATH|RUNPATH"
sha256sum /eu/bin/ldpc_slot_hp /eu/ldpc_slot_hp.cpp > /eu/bin/BUILD_INFO.txt; date '+%F %T' >> /eu/bin/BUILD_INFO.txt
