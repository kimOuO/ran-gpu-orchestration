#!/bin/bash
# 在 25-3-cubb 容器內重編 sm_86 版 cuPHY（不掛 GPU、uid 1000、CPU 20-31、nice 19）
F=/home/mitlab/stress_test/kubeflow/standalone/results/fullL1_1210
date "+start %F %T"
docker run --rm --name p232_build86 --user 1000 -e HOME=/tmp --cpuset-cpus 20-31 \
  -v $F/src/a_25.3.2:/opt/nvidia/cuBB --entrypoint /bin/bash \
  nvcr.io/nvidia/aerial/aerial-cuda-accelerated-ran:25-3-cubb -c "
  cd /opt/nvidia/cuBB && nice -n 19 cmake -Bbuild86 -GNinja -DCMAKE_TOOLCHAIN_FILE=cuPHY/cmake/toolchains/native -DCMAKE_CUDA_ARCHITECTURES=86-real && \
  nice -n 19 ninja -C build86 -j 12 cuphy_ex_pusch_rx_multi_pipe cuphy_ex_pdsch_tx_multi_cell cubb_gpu_test_bench; echo exit=\$?"
date "+end %F %T"
