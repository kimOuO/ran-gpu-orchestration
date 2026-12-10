// ldpc_slot_hp（11-28 階段 1j）：ldpc_slot 的複本，唯一差別＝所有解碼送到「最高 CUDA stream 優先序」的非阻塞 stream（每個 context 各一條），
// 取代預設 stream；同步方式（cudaDeviceSynchronize）、排程、計時、Green Context 都與 ldpc_slot 相同。取得的優先序印到 stdout 並寫 <out>.prio。
// LDPC 時槽驅動器（研究用）：以 cuPHY LDPC 解碼器代表實體層在 GPU 上的佔用。
// sweep 模式：對不同碼塊數各重複 reps 次，量單次解碼時間。
// trace 模式：讀排程檔（每行「時槽起點_微秒 碼塊數」），在指定時間點解碼該時槽的碼塊，記錄延遲。
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <vector>
#include <map>
#include <memory>
#include <string>
#include <algorithm>
#include <fstream>
#include <sstream>
#include <cuda.h>
#include "cuphy.hpp"
#include "ldpc/ldpc_api.hpp"
#include "ldpc_decode_test_vec_gen.hpp"
using clk = std::chrono::steady_clock;
static double us_since(clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::micro>(b - a).count(); }

struct Slice { cuphy::tensor_ref llr, dec; std::unique_ptr<cuphy::LDPC_decode_tensor_params> p; };

int main(int argc, char** argv)
{
    std::string mode = "sweep", sched, out = "ldpc_out.csv", list = "1,2,4,8,16,32,64,128,256";
    int maxcw = 512, iters = 10, reps = 200, gsm = 0; float rate = 0.67f, snr = 10.f; double t0e = 0; std::string smset; std::map<int, CUcontext> gctx;
    for(int i = 1; i < argc; i++) {
        std::string a = argv[i]; auto nx = [&]() { return std::string(argv[++i]); };
        if(a == "--mode") mode = nx(); else if(a == "--sched") sched = nx(); else if(a == "--out") out = nx();
        else if(a == "--list") list = nx(); else if(a == "--maxcw") maxcw = std::stoi(nx());
        else if(a == "--iters") iters = std::stoi(nx()); else if(a == "--reps") reps = std::stoi(nx());
        else if(a == "--rate") rate = std::stof(nx()); else if(a == "--sm") gsm = std::stoi(nx()); else if(a == "--snr") snr = std::stof(nx());
        else if(a == "--t0") t0e = std::stod(nx()); else if(a == "--smset") smset = nx();   // --smset：動態模式，排程檔第三欄是該時槽實體層用的 SM 數
    }
    if(gsm > 0) {   // Green Context：本行程（實體層）只用 gsm 個 SM；在 cuPHY 建立任何資源之前設為目前 context
        cuInit(0); CUdevice dv; cuDeviceGet(&dv, 0); CUcontext pc; cuDevicePrimaryCtxRetain(&pc, dv); cuCtxSetCurrent(pc);
        CUdevResource all, g[1], rem; unsigned ng = 1; cuDeviceGetDevResource(dv, &all, CU_DEV_RESOURCE_TYPE_SM);
        if(cuDevSmResourceSplitByCount(g, &ng, &all, &rem, 0, gsm) != CUDA_SUCCESS) { printf("green split failed\n"); return 1; }
        CUdevResourceDesc d; cuDevResourceGenerateDesc(&d, g, 1); CUgreenCtx gc; cuGreenCtxCreate(&gc, d, dv, CU_GREEN_CTX_DEFAULT_STREAM);
        CUcontext c; cuCtxFromGreenCtx(&c, gc); cuCtxSetCurrent(c); printf("green context: %u SMs\n", g[0].sm.smCount);
    }
    if(!smset.empty()) {   // 動態模式：預建每一種大小的 Green Context（都從第 0 個 SM 起算），之後逐時槽切換
        cuInit(0); CUdevice dv; cuDeviceGet(&dv, 0); CUcontext pc; cuDevicePrimaryCtxRetain(&pc, dv); cuCtxSetCurrent(pc);
        CUdevResource all; cuDeviceGetDevResource(dv, &all, CU_DEV_RESOURCE_TYPE_SM);
        std::stringstream ss(smset); std::string tok; CUcontext last = nullptr;
        while(std::getline(ss, tok, ',')) { int n = std::stoi(tok); CUdevResource g[1], rem; unsigned ng = 1;
            if(cuDevSmResourceSplitByCount(g, &ng, &all, &rem, 0, n) != CUDA_SUCCESS) { printf("green split failed %d\n", n); return 1; }
            CUdevResourceDesc d; cuDevResourceGenerateDesc(&d, g, 1); CUgreenCtx gc; cuGreenCtxCreate(&gc, d, dv, CU_GREEN_CTX_DEFAULT_STREAM);
            CUcontext c; cuCtxFromGreenCtx(&c, gc); gctx[n] = c; last = c; printf("green context %d -> %u SMs\n", n, g[0].sm.smCount); }
        cuCtxSetCurrent(last);
    }
    std::map<CUcontext, cudaStream_t> hs; int prLeast = 0, prGreatest = 0;   // 階段 1j：每個 context 一條最高優先序 stream
    auto mkhs = [&]() { CUcontext cc = nullptr; cuCtxGetCurrent(&cc); if(hs.count(cc)) return; cudaDeviceGetStreamPriorityRange(&prLeast, &prGreatest);
        cudaStream_t s; cudaError_t e = cudaStreamCreateWithPriority(&s, cudaStreamNonBlocking, prGreatest); int got = 99; cudaStreamGetPriority(s, &got);
        printf("hp stream ctx %p: range least %d greatest %d -> rc %d got %d\n", (void*)cc, prLeast, prGreatest, (int)e, got); hs[cc] = s; };
    auto curhs = [&]() -> cudaStream_t { CUcontext cc = nullptr; cuCtxGetCurrent(&cc); auto it = hs.find(cc); return it == hs.end() ? nullptr : it->second; };
    cuphy::device gpu; printf("%s\n", gpu.desc().c_str());
    cuphy::context ctx; cuphy::rng rng;
    ldpc_decode_test_vec_gen tv(ctx, rng, test_vec_gen_params(CUPHY_R_16F, 1, 384, 0, maxcw, 8448, rate, 0, 2, snr, false));
    const auto& c = tv.config(); tv.print_config(); tv.generate();
    cuphy::tensor_device tDec(CUPHY_BIT, c.K, c.num_cw, cuphy::tensor_flags::align_coalesce);
    cuphy::LDPC_decoder dec(ctx);
    cuphy::LDPC_decode_config cfg(CUPHY_R_16F, c.mb, c.Z, iters, 32.0f, c.Kb, 0.0f, 0, c.BG, 0, nullptr);
    dec.set_normalization(cfg);
    cuphy::tensor_ref tLLR(tv.LLR_desc(), tv.LLR_addr());
    std::map<int, std::unique_ptr<Slice>> cache;
    auto get = [&](int n) -> Slice& {
        n = std::min(n, c.num_cw);
        auto it = cache.find(n); if(it != cache.end()) return *it->second;
        auto s = std::make_unique<Slice>();
        cuphy::index_group g(cuphy::dim_all(), cuphy::index_range(0, n));
        s->llr = tLLR.subset(g); s->dec = tDec.subset(g);
        s->p.reset(new cuphy::LDPC_decode_tensor_params(cfg, s->dec.desc().handle(), s->dec.addr(), s->llr.desc().handle(), s->llr.addr()));
        Slice& r = *s; cache[n] = std::move(s); return r;
    };
    { CUcontext keep = nullptr; cudaFree(0); cuCtxGetCurrent(&keep); for(auto& kv : gctx) { cuCtxSetCurrent(kv.second); mkhs(); } cuCtxSetCurrent(keep); mkhs(); }
    { FILE* fp = fopen((out + ".prio").c_str(), "w"); if(fp) { for(auto& kv : hs) { int g_ = 99; cudaStreamGetPriority(kv.second, &g_); fprintf(fp, "ctx %p least %d greatest %d got %d\n", (void*)kv.first, prLeast, prGreatest, g_); } fclose(fp); } }
    FILE* fo = fopen(out.c_str(), "w");
    if(mode == "sweep") {
        fprintf(fo, "ncb,reps,mean_us,p50_us,p99_us,max_us\n");
        std::stringstream ss(list); std::string tok;
        while(std::getline(ss, tok, ',')) {
            int n = std::stoi(tok); Slice& s = get(n);
            for(int w = 0; w < 10; w++) dec.decode(*s.p, curhs()); cudaDeviceSynchronize();
            std::vector<double> v;
            for(int r = 0; r < reps; r++) { auto a = clk::now(); dec.decode(*s.p, curhs()); cudaDeviceSynchronize(); v.push_back(us_since(a, clk::now())); }
            std::sort(v.begin(), v.end()); double m = 0; for(double x : v) m += x; m /= v.size();
            fprintf(fo, "%d,%d,%.1f,%.1f,%.1f,%.1f\n", n, reps, m, v[v.size() / 2], v[(size_t)(v.size() * 0.99)], v.back());
            printf("ncb=%4d mean=%8.1f p50=%8.1f p99=%8.1f max=%8.1f us\n", n, m, v[v.size() / 2], v[(size_t)(v.size() * 0.99)], v.back());
        }
    } else {
        std::ifstream f(sched); std::vector<std::pair<double, int>> sl; std::vector<int> sm; double t; int n; std::string line;
        while(std::getline(f, line)) { std::stringstream ls(line); int m = 0; if(!(ls >> t >> n)) continue; ls >> m; sl.push_back({t, n}); sm.push_back(m); }
        for(auto& x : sl) if(x.second > 0) get(x.second);
        for(int w = 0; w < 10; w++) { dec.decode(*get(64).p, curhs()); } cudaDeviceSynchronize();
        for(auto& kv : gctx) { cuCtxSetCurrent(kv.second); for(int w = 0; w < 5; w++) dec.decode(*get(64).p, curhs()); cudaDeviceSynchronize(); }
        int cur = -1;
        fprintf(fo, "slot,sched_us,ncb,start_late_us,exec_us,lat_us,sm\n");
        auto t0 = clk::now() + std::chrono::milliseconds(200);
        if(t0e > 0) { double nowe = std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count(); t0 = clk::now() + std::chrono::nanoseconds((long long)((t0e - nowe) * 1e9)); }
        for(size_t i = 0; i < sl.size(); i++) {
            auto due = t0 + std::chrono::nanoseconds((long long)(sl[i].first * 1000));
            while(clk::now() < due) {}
            if(!gctx.empty() && sm[i] != cur && gctx.count(sm[i])) { cuCtxSetCurrent(gctx[sm[i]]); cur = sm[i]; }
            auto a = clk::now();
            if(sl[i].second > 0) { dec.decode(*get(sl[i].second).p, curhs()); cudaDeviceSynchronize(); }
            auto b = clk::now();
            fprintf(fo, "%zu,%.1f,%d,%.1f,%.1f,%.1f,%d\n", i, sl[i].first, sl[i].second, us_since(due, a), us_since(a, b), us_since(due, b), sm[i]);
        }
        printf("trace slots=%zu done\n", sl.size());
    }
    fclose(fo); return 0;
}
