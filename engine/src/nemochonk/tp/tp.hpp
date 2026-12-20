// tp: tp.hpp
#include "tp_part01.cuh"
            return true;
        };
        if(!cached&&!parallel(schedule,err))return false;
        if(dump)root.impl_->taps_dumped=true;
        bool dispatched=graph&&lanes[0].thread.joinable();
        if(dispatched){
            if(!run(slot,err))return false;
        }else{
            if(graph)for(int r=0;r<4;r++){
                auto& w=work[r];auto& g=ranks[r].impl_->gpus[0];
                NC_CUDA_CHECK(cudaSetDevice(w.dev));
                if(measure)lanes[r].time=std::chrono::steady_clock::now();
                NC_CUDA_CHECK(cudaGraphLaunch(w.exec[slot],g.stream));
            }
            auto& g=ranks[0].impl_->gpus[0];
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            NC_CUDA_CHECK(cudaMemcpyAsync(host,work[0].result,sizeof(*host),cudaMemcpyDeviceToHost,g.stream));
        }
        if(measure&&graph)record();
        if(!dispatched||logits)for(int r=0;r<4;r++){
            auto& g=ranks[r].impl_->gpus[0];
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            if(!dispatched)NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
            if(logits)NC_CUDA_CHECK(cudaMemcpy(logits->data()+r*V,g.d_logits,V*sizeof(float),cudaMemcpyDeviceToHost));
        }
        if(host->fault || host->count<1 || host->count>depth+1){
            err="TP4 failed to exchange data, reload required";return false;
        }
        if(greedy)*greedy=host->ids[0];
        if(output)output->assign(host->ids,host->ids+host->count);
        root.cur_pos_+=depth?host->count:count;
        auto& st=root.stats_;
        st.total_expert_lookups+=((count+depth)*28+depth)*10;
        st.vram_expert_hits=st.total_expert_lookups;
        if(depth || gated){st.mtp_drafted+=depth;st.mtp_accepted+=host->count-1;st.mtp_steps++;}
        return true;
    }
};

bool NcEngine::score_mtp(int token,int depth,std::vector<float>& logits,int& best,std::string& err){
    if(!tp_ && opts_.split_fast && placement_.mtp_loaded && depth>=1 && depth<=3 &&
       cur_pos_>0 && cur_pos_+depth<opts_.max_ctx){
        std::vector<int> result;
        if(!step_split(token,depth,result,err,&logits))return false;
        best=result.front();
        return true;
    }
    if(!tp_ || !placement_.mtp_loaded || depth<1 || depth>5 || !cur_pos_ || cur_pos_>=opts_.max_ctx){
        err="score_mtp requires TP4 (1..5) or split-fast (1..3) with MTP and a prefilled prompt";
        return false;
    }
    depth=std::min({depth,opts_.max_chunk-1,opts_.max_ctx-cur_pos_-1});
    return tp_->forward(*this,&token,1,depth,nullptr,&logits,&best,err);
}

bool NcEngine::load(const NcEngineOpts& opts,std::string& err){
    unload();
    if(opts.load_mtp && (opts.mtp_depth<1||opts.mtp_depth>5)){err="MTP depth must be 1..5";return false;}
    if(opts.placement!="auto"&&opts.placement!="tp4"&&opts.placement!="split"){
        err="unknown placement";return false;
    }
    if(opts.tp_wire!="bf16"&&opts.tp_wire!="fp32"){err="unknown TP wire type";return false;}
    if(opts.tp_mx_q8 < -1 || opts.tp_mx_q8 > 1){
        err="invalid TP routed activation mode";return false;
    }
    if(opts.tp_stripes!=16&&opts.tp_stripes!=32&&opts.tp_stripes!=64){
        err="TP prefill needs 16, 32 or 64 stripes";return false;
    }
    if((opts.stage_min && opts.stage_min<5) || opts.stage_warm<0 ||
       (opts.stage_warm && !opts.stage_min)){
        err="--stage-min needs at least 5 rows for warmup";return false;
    }
    if ((opts.stage_min || opts.split_fast || opts.split_pipe || opts.cpu_q8 ||
         (!opts.expert_profile.empty() && opts.expert_profile != "auto" && opts.expert_profile != "off") ||
         !opts.route_trace.empty()) && (opts.placement!="split" || !opts.split_fast)) {
        err="split options require --placement split --split-fast";return false;
    }
    bool possible=opts.gpu_ids.size()==4&&opts.peer_device<0&&opts.split_block<0&&
        opts.fixed_slots<0&&opts.vram_experts_cap_gib<0&&opts.max_chunk>=4&&opts.max_chunk<=4096&&
        !NcGgufDir::is_gguf_path(opts.model_dir);
    if(possible&&opts.placement!="split"){
        auto ids=opts.gpu_ids;
        std::sort(ids.begin(),ids.end());
        if(ids[0]<0||std::adjacent_find(ids.begin(),ids.end())!=ids.end()){
            err="need four distinct GPU ids";return false;
        }
        if(!parse_nc_config(opts.model_dir+"/params.json",cfg_,err))return false;
        const auto& c=cfg_;
        possible=c.dim==3072&&c.num_blocks()==40&&c.vocab_size==262144&&c.num_experts==512&&
            c.n_heads==16&&c.head_dim==256&&c.n_kv_heads==1&&c.gdp_n_qk_heads==24&&c.gdp_n_v_heads==24&&
            c.gdp_qk_head_dim==128&&c.gdp_v_head_dim==64&&c.gdp_num_householder==3&&c.num_gdp_layers==32&&
            c.expert_hidden_dim==4096&&c.expert_latent_dim==768&&c.dsa_topk==2048&&
            c.hidden_dim==12288&&c.num_experts_per_tok==10&&(!opts.load_mtp||c.mtp_shortcut_moe);
        if(possible){
            if(!(opts.mtp_floor>=0 && opts.mtp_floor<=1) ||
               (opts.mtp_floor>0 && (!opts.load_mtp || !opts.graphs || !opts.tp_parallel ||
                                     !opts.dump_taps_dir.empty()))){
                err="TP4 probability gating needs MTP, graphs, parallel launch and no taps";return false;
            }
            impl_->taps_dumped=false;opts_=opts;
            auto tp=std::make_unique<Tp>();
            if(tp->init(*this,err)){tp_=std::move(tp);return true;}
            if(opts.placement=="tp4" || (err.find("insufficient free memory")==std::string::npos &&
                err!="TP4 requires sm_80 or newer"))return false;
            std::fprintf(stderr,"[tp4] %s, using split\n",err.c_str());err.clear();
        }
    }
    if(opts.placement=="tp4"){err="TP4 needs official Nano and four resident GPUs";return false;}
    if(opts.load_mtp && opts.mtp_depth>3){err="MTP depths 4 and 5 need TP4";return false;}
    return load_local(opts,-1,err);
}
