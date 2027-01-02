// iq: iq_amd_gfx1151_exp8.cuh - gfx1151_exp8

#pragma once

bool gfx1151_exp8(int dev) {
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    return strata::kernels::hip_unsloth::hip_exp8_auto_enabled(dev);
#else
    (void) dev;
    return false;
#endif
}
int g_exp_mode = -1;   // native_expert_set_mode (the bench); -1 = STRATA_EXP_MODE, else the card's default
