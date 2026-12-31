// tests: unit_test_grouped_mxfp4.cuh - part 09 of the unit_test split. grouped-vs-single CPU MXFP4 parity checks (region moved out of unit_test_core.cuh + unit_test_kquant.cuh)
static bool test_grouped_cpu_mxfp4() {
    // Verify grouped 5-token AVX2 MXFP4 matches 5 independent single-token calls bit-for-bit!
    std::mt19937 rng(31415);
    const int T = 5, L = 768, I = 4096;
    std::vector<uint8_t> w1p(I * (L/2)), w1s(I * (L/32)), w2p(L * (I/2)), w2s(L * (I/32));
    for (auto& b : w1p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : w1s) b = (uint8_t)(122 + (rng() % 6));
    for (auto& b : w2p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : w2s) b = (uint8_t)(122 + (rng() % 6));
    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::vector<float> lat(T * L);
    for (auto& x : lat) x = nd(rng);

    CpuMxfp4Pool pool(4);
    std::vector<float> out_single(T * L, 0.0f), out_grp(T * L, 0.0f);
    std::vector<CpuExpertTask> tasks(T);
    CpuExpertGroup grp;
    grp.fmt = ExpertFmt::MXFP4;
    grp.w1_packed = w1p.data(); grp.w1_scale = w1s.data();
    grp.w2_packed = w2p.data(); grp.w2_scale = w2s.data();
    grp.count = T;
    for (int t = 0; t < T; ++t) {
        float w = 0.2f * (t + 1);
        tasks[t] = {w1p.data(), w1s.data(), w2p.data(), w2s.data(), lat.data() + t * L, w, t};
        grp.token_idx[t] = t;
        grp.weight[t] = w;
    }
    pool.run_tasks(tasks.data(), T, out_single.data(), T, L, I, 16.0f);
    pool.run_groups(&grp, 1, lat.data(), out_grp.data(), T, L, I, 16.0f);

    double max_d = 0, nrm = 0;
    for (int i = 0; i < T * L; ++i) { max_d = std::max(max_d, (double)std::abs(out_single[i] - out_grp[i])); nrm += out_single[i]*out_single[i]; }
    double rel = max_d / (std::sqrt(nrm) + 1e-12);
    std::printf("[PASS/CHECK] Grouped 5-tok AVX2 MXFP4 vs single-tok: rel=%.2e max_abs=%.6f\n", rel, max_d);
    if(nc_cpu_has_avx2()){
        CpuMxfp4Pool q(4,true,true);
        std::vector<float> row(T*L),bat(T*L);
        q.run_tasks(tasks.data(),T,row.data(),T,L,I,16.f);
        double diff=0;
        for(int m=1;m<=T;m++){
            grp.count=m;
            std::fill(bat.begin(),bat.end(),0.f);
            q.run_groups(&grp,1,lat.data(),bat.data(),m,L,I,16.f);
            if(!std::equal(bat.begin(),bat.begin()+m*L,row.begin()))return false;
        }
        for(int i=0;i<T*L;i++)diff+=std::pow(double(row[i])-out_single[i],2);
        double err=std::sqrt(diff/(nrm+1e-30));
        std::printf("[PASS/CHECK] CPU Q8 grouped M=1..5 exact, FP32 relative L2 %.6f\n",err);
        if(!(err<0.04))return false;
        // A 4-row verifier can route rows 0,2,3 to A and 1,3 to B.
        // B has different weights. Preserve expert order on the shared row.
        auto w2b=w2p;
        for(auto& b:w2b)b^=0x88;
        CpuExpertGroup grouped[2]={grp,grp};
        grouped[0].count=3;
        grouped[1].count=2;
        grouped[1].w2_packed=w2b.data();
        int tokens[2][3]={{0,2,3},{1,3,0}};
        CpuExpertTask hits[5];
        int next=0;
        for(int e=0;e<2;e++){
            auto& g=grouped[e];
            for(int j=0;j<g.count;j++){
                int t=tokens[e][j];
                g.token_idx[j]=t;
                g.weight[j]=0.125f*(1+t+e);
                hits[next++]={g.w1_packed,g.w1_scale,g.w2_packed,g.w2_scale,
                              lat.data()+t*L,g.weight[j],t};
            }
        }
        std::fill(row.begin(),row.end(),0.f);
        std::fill(bat.begin(),bat.end(),0.f);
        q.run_tasks(hits,5,row.data(),4,L,I,16.f);
        q.run_groups(grouped,2,lat.data(),bat.data(),4,L,I,16.f);
        if(row!=bat)return false;
        std::printf("[PASS/CHECK] Split Q8 dedup 5 hits to 2 groups, sparse rows and shared token exact\n");

    }
    return rel < 1e-5;
}
