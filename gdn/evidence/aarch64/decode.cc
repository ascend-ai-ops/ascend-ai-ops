#include "tl_templates/ascend/common.h"
#include "acl/acl.h"
#include <runtime/rt_ffts.h>
using namespace Catlass;
using uint = unsigned int;
using uchar = unsigned char;
using ushort = unsigned short;

extern "C" __global__ __aicore__ void fused_gdn_gating_kernel_kernel( GM_ADDR A_log_handle,  GM_ADDR a_handle,  GM_ADDR b_handle,  GM_ADDR dt_bias_handle,  GM_ADDR g_out_handle,  GM_ADDR beta_out_handle, int32_t num_batches, float softplus_beta, float softplus_threshold, uint64_t fftsAddr) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
  AscendC::TPipe pipe;

  AscendC::GlobalTensor<float> A_log;
  A_log.SetGlobalBuffer((__gm__ float*)A_log_handle);
  AscendC::GlobalTensor<bfloat16_t> a;
  a.SetGlobalBuffer((__gm__ bfloat16_t*)a_handle);
  AscendC::GlobalTensor<bfloat16_t> b;
  b.SetGlobalBuffer((__gm__ bfloat16_t*)b_handle);
  AscendC::GlobalTensor<float> dt_bias;
  dt_bias.SetGlobalBuffer((__gm__ float*)dt_bias_handle);
  AscendC::GlobalTensor<float> g_out;
  g_out.SetGlobalBuffer((__gm__ float*)g_out_handle);
  AscendC::GlobalTensor<bfloat16_t> beta_out;
  beta_out.SetGlobalBuffer((__gm__ bfloat16_t*)beta_out_handle);

  AscendC::TBuf<AscendC::TPosition::A2> ascend_l0a;
  pipe.InitBuffer(ascend_l0a, 65536);
  AscendC::TBuf<AscendC::TPosition::B2> ascend_l0b;
  pipe.InitBuffer(ascend_l0b, 65536);
  AscendC::TBuf<AscendC::TPosition::A1> ascend_l1; pipe.InitBuffer(ascend_l1, 524032);
  AscendC::TBuf<AscendC::TPosition::CO1> ascend_l0c; pipe.InitBuffer(ascend_l0c, 131072);
  AscendC::TBuf<AscendC::TPosition::VECCALC> ascend_ub; pipe.InitBuffer(ascend_ub, 196352);
  pipe.Destroy();
  auto cid = AscendC::GetBlockIdx();
  if ASCEND_IS_AIV {
    cid = cid / 2;
  }
  auto A_log_ub = ascend_ub.GetWithOffset<float>(32, 0);
  auto dt_bias_base_ub = ascend_ub.GetWithOffset<float>(32, 128);
  auto neg_exp_A_ub = ascend_ub.GetWithOffset<float>(1024, 4352);
  auto tmp_ub = ascend_ub.GetWithOffset<uint8_t>(4096, 256);
  auto dt_bias_ub = ascend_ub.GetWithOffset<float>(1024, 8448);
  auto a_half_ub = ascend_ub.GetWithOffset<bfloat16_t>(1024, 12544);
  auto b_half_ub = ascend_ub.GetWithOffset<bfloat16_t>(1024, 14592);
  auto x_ub = ascend_ub.GetWithOffset<float>(1024, 16640);
  auto beta_x_ub = ascend_ub.GetWithOffset<float>(1024, 20736);
  auto softplus_abs_ub = ascend_ub.GetWithOffset<float>(1024, 24832);
  auto softplus_tmp_ub = ascend_ub.GetWithOffset<float>(1024, 28928);
  auto beta_fp32_ub = ascend_ub.GetWithOffset<float>(1024, 33024);
  auto softplus_cmp_mask_ub = ascend_ub.GetWithOffset<uint8_t>(128, 37120);
  auto vid = AscendC::GetSubBlockIdx();
  if ASCEND_IS_AIV {
    if ASCEND_IS_AIV {
      tl::ascend::copy_gm_to_ub<float, 32, 1>(A_log_ub[0], A_log[0], 32, 1, 32, 0.000000e+00f);
      AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(1);
      AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(1);
      AscendC::Exp(A_log_ub[0], A_log_ub[0], 32);
      AscendC::PipeBarrier<PIPE_V>();
      {
      AscendC::Muls(A_log_ub[0], A_log_ub[0], -1.000000e+00f, 32);
      }
      tl::ascend::copy_gm_to_ub<float, 32, 1>(dt_bias_base_ub[0], dt_bias[0], 32, 1, 32, 0.000000e+00f);
      AscendC::PipeBarrier<PIPE_V>();
      tl::ascend::Broadcast<float, 2, 0, false>(neg_exp_A_ub[0],A_log_ub[0],tmp_ub[0],(uint32_t[]){32, 32}, (uint32_t[]){1, 32});
      AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(2);
      AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(2);
      AscendC::PipeBarrier<PIPE_V>();
      tl::ascend::Broadcast<float, 2, 0, false>(dt_bias_ub[0],dt_bias_base_ub[0],tmp_ub[0],(uint32_t[]){32, 32}, (uint32_t[]){1, 32});
      int32_t condval_1;
      if (((((cid * 2) + vid) * ((num_batches + 3071) / 3072)) < ((num_batches + 31) / 32))) {
        condval_1 = (((num_batches + 31) / 32) - (((cid * 2) + vid) * ((num_batches + 3071) / 3072)));
      } else {
        condval_1 = 0;
      }
      int32_t condval;
      if ((condval_1 < ((num_batches + 3071) / 3072))) {
        int32_t condval_2;
        if (((((cid * 2) + vid) * ((num_batches + 3071) / 3072)) < ((num_batches + 31) / 32))) {
          condval_2 = (((num_batches + 31) / 32) - (((cid * 2) + vid) * ((num_batches + 3071) / 3072)));
        } else {
          condval_2 = 0;
        }
        condval = condval_2;
      } else {
        condval = ((num_batches + 3071) / 3072);
      }
      for (int32_t chunk_idx = 0; chunk_idx < condval; ++chunk_idx) {
        AscendC::PipeBarrier<PIPE_ALL>();
        if (0 < chunk_idx) {
          AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(7);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        int32_t condval_3;
        if (((((((cid * 2) + vid) * ((num_batches + 3071) / 3072)) * 32) + (chunk_idx * 32)) < num_batches)) {
          condval_3 = ((num_batches - ((((cid * 2) + vid) * ((num_batches + 3071) / 3072)) * 32)) - (chunk_idx * 32));
        } else {
          condval_3 = 0;
        }
        bool is_full_chunk = (32 <= condval_3);
        AscendC::PipeBarrier<PIPE_ALL>();
        if (is_full_chunk) {
          tl::ascend::copy_gm_to_ub<bfloat16_t, 32, 32>(a_half_ub[0], a[(((((cid * 2) + vid) * ((num_batches + 3071) / 3072)) * 1024) + (chunk_idx * 1024))], 32, ((1 <= ((8192 - (((cid * 2) + vid) * ((num_batches + 3071) / 3072))) - chunk_idx)) ? 32 : ((((((cid * 2) + vid) * ((num_batches + 3071) / 3072)) + chunk_idx) < 8192) ? ((262144 - ((((cid * 2) + vid) * ((num_batches + 3071) / 3072)) * 32)) - (chunk_idx * 32)) : 0)), 32, bfloat16_t(0.000000e+00f));
          tl::ascend::copy_gm_to_ub<bfloat16_t, 32, 32>(b_half_ub[0], b[(((((cid * 2) + vid) * ((num_batches + 3071) / 3072)) * 1024) + (chunk_idx * 1024))], 32, ((1 <= ((8192 - (((cid * 2) + vid) * ((num_batches + 3071) / 3072))) - chunk_idx)) ? 32 : ((((((cid * 2) + vid) * ((num_batches + 3071) / 3072)) + chunk_idx) < 8192) ? ((262144 - ((((cid * 2) + vid) * ((num_batches + 3071) / 3072)) * 32)) - (chunk_idx * 32)) : 0)), 32, bfloat16_t(0.000000e+00f));
        } else {
          int32_t condval_4;
          if (((((((cid * 2) + vid) * ((num_batches + 3071) / 3072)) * 32) + (chunk_idx * 32)) < num_batches)) {
            condval_4 = ((num_batches - ((((cid * 2) + vid) * ((num_batches + 3071) / 3072)) * 32)) - (chunk_idx * 32));
          } else {
            condval_4 = 0;
          }
          for (int32_t r = 0; r < condval_4; ++r) {
            AscendC::PipeBarrier<PIPE_MTE2>();
            tl::ascend::copy_gm_to_ub<bfloat16_t, 32, 1>(a_half_ub[(r * 32)], a[((((((cid * 2) + vid) * ((num_batches + 3071) / 3072)) * 1024) + (chunk_idx * 1024)) + (r * 32))], 8388608, ((-262143 <= (((0 - r) - ((((cid * 2) + vid) * ((num_batches + 3071) / 3072)) * 32)) - (chunk_idx * 32))) ? 1 : 0), 32, bfloat16_t(0.000000e+00f));
            tl::ascend::copy_gm_to_ub<bfloat16_t, 32, 1>(b_half_ub[(r * 32)], b[((((((cid * 2) + vid) * ((num_batches + 3071) / 3072)) * 1024) + (chunk_idx * 1024)) + (r * 32))], 8388608, ((-262143 <= (((0 - r) - ((((cid * 2) + vid) * ((num_batches + 3071) / 3072)) * 32)) - (chunk_idx * 32))) ? 1 : 0), 32, bfloat16_t(0.000000e+00f));
          }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::PipeBarrier<PIPE_ALL>();
        if (num_batches == 1) {
          tl::ascend::copy_ub_to_ub<bfloat16_t, bfloat16_t, 32>(a_half_ub[32], a_half_ub[0], 1, 32, 32, 1, 32, 32);
          tl::ascend::copy_ub_to_ub<bfloat16_t, bfloat16_t, 32>(b_half_ub[32], b_half_ub[0], 1, 32, 32, 1, 32, 32);
          AscendC::PipeBarrier<PIPE_V>();
          AscendC::Cast(x_ub[0], a_half_ub[0], AscendC::RoundMode::CAST_NONE, 64);
          AscendC::PipeBarrier<PIPE_V>();
          AscendC::Axpy(x_ub[0], dt_bias_ub[0], 1.000000e+00f, 64);
          AscendC::PipeBarrier<PIPE_V>();
          {
          AscendC::Muls(beta_x_ub[0], x_ub[0], softplus_beta, 64);
          }
          AscendC::PipeBarrier<PIPE_V>();
          AscendC::Abs(softplus_abs_ub[0], beta_x_ub[0], 64);
          AscendC::PipeBarrier<PIPE_V>();
          {
          AscendC::Muls(softplus_tmp_ub[0], softplus_abs_ub[0], -1.000000e+00f, 64);
          }
          AscendC::PipeBarrier<PIPE_V>();
          AscendC::Exp(beta_fp32_ub[0], softplus_tmp_ub[0], 64);
          AscendC::PipeBarrier<PIPE_V>();
          {
          AscendC::Adds(beta_fp32_ub[0], beta_fp32_ub[0], 1.000000e+00f, 64);
          }
          AscendC::PipeBarrier<PIPE_V>();
          AscendC::Ln(softplus_tmp_ub[0], beta_fp32_ub[0], 64);
          AscendC::CompareScalar(softplus_cmp_mask_ub[0], beta_x_ub[0], softplus_threshold, AscendC::CMPMODE::GT, 64);
          AscendC::PipeBarrier<PIPE_V>();
          AscendC::Add(beta_x_ub[0], beta_x_ub[0], softplus_abs_ub[0], 64);
          AscendC::PipeBarrier<PIPE_V>();
          {
          AscendC::Muls(beta_x_ub[0], beta_x_ub[0], (5.000000e-01f / softplus_beta), 64);
          }
          AscendC::PipeBarrier<PIPE_V>();
          AscendC::Axpy(beta_x_ub[0], softplus_tmp_ub[0], (1.000000e+00f / softplus_beta), 64);
          AscendC::PipeBarrier<PIPE_V>();
AscendC::Select(beta_x_ub[0], softplus_cmp_mask_ub[0], x_ub[0], beta_x_ub[0], AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, 64);
          AscendC::PipeBarrier<PIPE_V>();
          AscendC::Cast(x_ub[0], b_half_ub[0], AscendC::RoundMode::CAST_NONE, 64);
          AscendC::PipeBarrier<PIPE_V>();
          AscendC::Sigmoid(beta_fp32_ub[0], x_ub[0], tmp_ub[0], 64);
          AscendC::PipeBarrier<PIPE_V>();
          AscendC::Mul(x_ub[0], neg_exp_A_ub[0], beta_x_ub[0], 64);
          AscendC::Cast(b_half_ub[0], beta_fp32_ub[0], AscendC::RoundMode::CAST_RINT, 64);
        } else {
          AscendC::Cast(x_ub[0], a_half_ub[0], AscendC::RoundMode::CAST_NONE, 1024);
          AscendC::PipeBarrier<PIPE_V>();
          AscendC::Axpy(x_ub[0], dt_bias_ub[0], 1.000000e+00f, 1024);
          AscendC::PipeBarrier<PIPE_V>();
          {
          AscendC::Muls(beta_x_ub[0], x_ub[0], softplus_beta, 1024);
          }
          AscendC::PipeBarrier<PIPE_V>();
          AscendC::Abs(softplus_abs_ub[0], beta_x_ub[0], 1024);
          AscendC::PipeBarrier<PIPE_V>();
          {
          AscendC::Muls(softplus_tmp_ub[0], softplus_abs_ub[0], -1.000000e+00f, 1024);
          }
          AscendC::PipeBarrier<PIPE_V>();
          AscendC::Exp(beta_fp32_ub[0], softplus_tmp_ub[0], 1024);
          AscendC::PipeBarrier<PIPE_V>();
          {
          AscendC::Adds(beta_fp32_ub[0], beta_fp32_ub[0], 1.000000e+00f, 1024);
          }
          AscendC::PipeBarrier<PIPE_V>();
          AscendC::Ln(softplus_tmp_ub[0], beta_fp32_ub[0], 1024);
          AscendC::CompareScalar(softplus_cmp_mask_ub[0], beta_x_ub[0], softplus_threshold, AscendC::CMPMODE::GT, 1024);
          AscendC::PipeBarrier<PIPE_V>();
          AscendC::Add(beta_x_ub[0], beta_x_ub[0], softplus_abs_ub[0], 1024);
          AscendC::PipeBarrier<PIPE_V>();
          {
          AscendC::Muls(beta_x_ub[0], beta_x_ub[0], (5.000000e-01f / softplus_beta), 1024);
          }
          AscendC::PipeBarrier<PIPE_V>();
          AscendC::Axpy(beta_x_ub[0], softplus_tmp_ub[0], (1.000000e+00f / softplus_beta), 1024);
          AscendC::PipeBarrier<PIPE_V>();
AscendC::Select(beta_x_ub[0], softplus_cmp_mask_ub[0], x_ub[0], beta_x_ub[0], AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, 1024);
          AscendC::PipeBarrier<PIPE_V>();
          AscendC::Cast(x_ub[0], b_half_ub[0], AscendC::RoundMode::CAST_NONE, 1024);
          AscendC::PipeBarrier<PIPE_V>();
          AscendC::Sigmoid(beta_fp32_ub[0], x_ub[0], tmp_ub[0], 1024);
          AscendC::PipeBarrier<PIPE_V>();
          AscendC::Mul(x_ub[0], neg_exp_A_ub[0], beta_x_ub[0], 1024);
          AscendC::Cast(b_half_ub[0], beta_fp32_ub[0], AscendC::RoundMode::CAST_RINT, 1024);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::PipeBarrier<PIPE_ALL>();
        if (is_full_chunk) {
          tl::ascend::copy_ub_to_gm<float, 32, 32>(g_out[(((((cid * 2) + vid) * ((num_batches + 3071) / 3072)) * 1024) + (chunk_idx * 1024))], x_ub[0], 32, ((1 <= ((8192 - (((cid * 2) + vid) * ((num_batches + 3071) / 3072))) - chunk_idx)) ? 32 : ((((((cid * 2) + vid) * ((num_batches + 3071) / 3072)) + chunk_idx) < 8192) ? ((262144 - ((((cid * 2) + vid) * ((num_batches + 3071) / 3072)) * 32)) - (chunk_idx * 32)) : 0)), 32);
          tl::ascend::copy_ub_to_gm<bfloat16_t, 32, 32>(beta_out[(((((cid * 2) + vid) * ((num_batches + 3071) / 3072)) * 1024) + (chunk_idx * 1024))], b_half_ub[0], 32, ((1 <= ((8192 - (((cid * 2) + vid) * ((num_batches + 3071) / 3072))) - chunk_idx)) ? 32 : ((((((cid * 2) + vid) * ((num_batches + 3071) / 3072)) + chunk_idx) < 8192) ? ((262144 - ((((cid * 2) + vid) * ((num_batches + 3071) / 3072)) * 32)) - (chunk_idx * 32)) : 0)), 32);
        } else {
          int32_t condval_5;
          if (((((((cid * 2) + vid) * ((num_batches + 3071) / 3072)) * 32) + (chunk_idx * 32)) < num_batches)) {
            condval_5 = ((num_batches - ((((cid * 2) + vid) * ((num_batches + 3071) / 3072)) * 32)) - (chunk_idx * 32));
          } else {
            condval_5 = 0;
          }
          for (int32_t r_1 = 0; r_1 < condval_5; ++r_1) {
            AscendC::PipeBarrier<PIPE_MTE3>();
            tl::ascend::copy_ub_to_gm<float, 32, 1>(g_out[((((((cid * 2) + vid) * ((num_batches + 3071) / 3072)) * 1024) + (chunk_idx * 1024)) + (r_1 * 32))], x_ub[(r_1 * 32)], 8388608, ((-262143 <= (((0 - r_1) - ((((cid * 2) + vid) * ((num_batches + 3071) / 3072)) * 32)) - (chunk_idx * 32))) ? 1 : 0), 32);
            tl::ascend::copy_ub_to_gm<bfloat16_t, 32, 1>(beta_out[((((((cid * 2) + vid) * ((num_batches + 3071) / 3072)) * 1024) + (chunk_idx * 1024)) + (r_1 * 32))], b_half_ub[(r_1 * 32)], 8388608, ((-262143 <= (((0 - r_1) - ((((cid * 2) + vid) * ((num_batches + 3071) / 3072)) * 32)) - (chunk_idx * 32))) ? 1 : 0), 32);
          }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::PipeBarrier<PIPE_ALL>();
        int32_t condval_7;
        if (((((cid * 2) + vid) * ((num_batches + 3071) / 3072)) < ((num_batches + 31) / 32))) {
          condval_7 = (((num_batches + 31) / 32) - (((cid * 2) + vid) * ((num_batches + 3071) / 3072)));
        } else {
          condval_7 = 0;
        }
        int32_t condval_6;
        if ((condval_7 < ((num_batches + 3071) / 3072))) {
          int32_t condval_8;
          if (((((cid * 2) + vid) * ((num_batches + 3071) / 3072)) < ((num_batches + 31) / 32))) {
            condval_8 = (((num_batches + 31) / 32) - (((cid * 2) + vid) * ((num_batches + 3071) / 3072)));
          } else {
            condval_8 = 0;
          }
          condval_6 = condval_8;
        } else {
          condval_6 = ((num_batches + 3071) / 3072);
        }
        if ((chunk_idx + 1) < condval_6) {
          AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(7);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
      }
    }
  }
}

void fused_gdn_gating_kernel_kernel_tiling() {
}

extern "C" void call(uint8_t* A_log_handle, uint8_t* a_handle, uint8_t* b_handle, uint8_t* dt_bias_handle, uint8_t* g_out_handle, uint8_t* beta_out_handle, int num_batches, float softplus_beta, float softplus_threshold, aclrtStream stream) {
  uint32_t fftsLen{0};
  uint64_t fftsAddr{0};
  rtGetC2cCtrlAddr(&fftsAddr, &fftsLen);
  fused_gdn_gating_kernel_kernel_tiling();
  fused_gdn_gating_kernel_kernel<<<(((0 > (num_batches - 1) ? 0 : (num_batches - 1)) / ((1 > ((num_batches + 3071) / 3072) ? 1 : ((num_batches + 3071) / 3072)) * 64)) + 1), nullptr, stream>>>(A_log_handle, a_handle, b_handle, dt_bias_handle, g_out_handle, beta_out_handle, num_batches, softplus_beta, softplus_threshold, fftsAddr);
}
