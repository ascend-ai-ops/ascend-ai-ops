#include "tl_templates/ascend/common.h"
#include "acl/acl.h"
#include <runtime/rt_ffts.h>
using namespace Catlass;
using uint = unsigned int;
using uchar = unsigned char;
using ushort = unsigned short;

extern "C" __global__ __aicore__ void main_kernel( GM_ADDR x_handle,  GM_ADDR z_handle,  GM_ADDR weight_handle,  GM_ADDR out_handle, uint64_t fftsAddr) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
  AscendC::TPipe pipe;

  AscendC::GlobalTensor<bfloat16_t> x;
  x.SetGlobalBuffer((__gm__ bfloat16_t*)x_handle);
  AscendC::GlobalTensor<bfloat16_t> z;
  z.SetGlobalBuffer((__gm__ bfloat16_t*)z_handle);
  AscendC::GlobalTensor<bfloat16_t> weight;
  weight.SetGlobalBuffer((__gm__ bfloat16_t*)weight_handle);
  AscendC::GlobalTensor<bfloat16_t> out;
  out.SetGlobalBuffer((__gm__ bfloat16_t*)out_handle);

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
  auto x_ub = ascend_ub.GetWithOffset<bfloat16_t>(2048, 0);
  auto z_ub = ascend_ub.GetWithOffset<bfloat16_t>(2048, 4096);
  auto w_ub = ascend_ub.GetWithOffset<bfloat16_t>(128, 8192);
  auto x32 = ascend_ub.GetWithOffset<float>(2048, 8448);
  auto z32 = ascend_ub.GetWithOffset<float>(2048, 16640);
  auto w32 = ascend_ub.GetWithOffset<float>(128, 24832);
  auto square = ascend_ub.GetWithOffset<float>(2048, 25344);
  auto norm = ascend_ub.GetWithOffset<float>(16, 33536);
  auto tmp_ub = ascend_ub.GetWithOffset<uint8_t>(4096, 33600);
  auto one = ascend_ub.GetWithOffset<float>(16, 37696);
  auto inv = ascend_ub.GetWithOffset<float>(16, 37760);
  auto factors = ascend_ub.GetWithOffset<float>(128, 37824);
  auto denom = ascend_ub.GetWithOffset<float>(2048, 38336);
  auto ones = ascend_ub.GetWithOffset<float>(2048, 46528);
  auto sigmoid = ascend_ub.GetWithOffset<float>(2048, 54720);
  auto result = ascend_ub.GetWithOffset<bfloat16_t>(2048, 62912);
  auto vid = AscendC::GetSubBlockIdx();
  if ASCEND_IS_AIV {
    tl::ascend::copy_gm_to_ub<bfloat16_t, 128, 16>(x_ub[0], x[((cid * 4096) + (vid * 2048))], 128, 16, 128, bfloat16_t(0.000000e+00f));
    tl::ascend::copy_gm_to_ub<bfloat16_t, 128, 16>(z_ub[0], z[((cid * 12288) + (vid * 2048))], 128, 16, 128, bfloat16_t(0.000000e+00f));
    tl::ascend::copy_gm_to_ub<bfloat16_t, 128, 1>(w_ub[0], weight[0], 128, 1, 128, bfloat16_t(0.000000e+00f));
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(1);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(1);
    AscendC::Cast(x32[0], x_ub[0], AscendC::RoundMode::CAST_NONE, 2048);
    AscendC::Cast(z32[0], z_ub[0], AscendC::RoundMode::CAST_NONE, 2048);
    AscendC::Cast(w32[0], w_ub[0], AscendC::RoundMode::CAST_NONE, 128);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(square[0], x32[0], x32[0], 2048);
    AscendC::PipeBarrier<PIPE_V>();
    tl::ascend::reduce_sum<float,  16,  128,  -1>(norm[0], square[0], tmp_ub[0], true);
    AscendC::PipeBarrier<PIPE_V>();
    {
    AscendC::Muls(norm[0], norm[0], 7.812500e-03f, 16);
    }
    AscendC::PipeBarrier<PIPE_V>();
    {
    AscendC::Adds(norm[0], norm[0], 1.000000e-06f, 16);
    }
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sqrt(norm[0], norm[0], 16);
    tl::ascend::Fill<float>(one[0], 1.000000e+00f, 16);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Div(inv[0], one[0], norm[0], 16);
    {
      AscendC::PipeBarrier<PIPE_V>();
      AscendC::Brcb<float>(factors[0], inv[0], uint8_t(2), AscendC::BrcbRepeatParams(uint16_t(1), uint16_t(8)));
      AscendC::PipeBarrier<PIPE_V>();
      const AscendC::BinaryRepeatParams row{1, 1, 0, 16, 16, 1};
      AscendC::Mul(x32[0], x32[0], factors[0], uint64_t(64), uint8_t(16), row);
      AscendC::Mul(x32[64], x32[64], factors[0], uint64_t(64), uint8_t(16), row);
    }
    {
      AscendC::PipeBarrier<PIPE_V>();
      const AscendC::BinaryRepeatParams rp{1, 1, 1, 16, 16, 0};
      AscendC::Mul(x32[0], x32[0], w32[0], uint64_t(64), uint8_t(16), rp);
      AscendC::Mul(x32[64], x32[64], w32[64], uint64_t(64), uint8_t(16), rp);
    }
    {
    AscendC::Muls(denom[0], z32[0], -1.000000e+00f, 2048);
    }
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Exp(denom[0], denom[0], 2048);
    AscendC::PipeBarrier<PIPE_V>();
    {
    AscendC::Adds(denom[0], denom[0], 1.000000e+00f, 2048);
    }
    tl::ascend::Fill<float>(ones[0], 1.000000e+00f, 2048);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Div(sigmoid[0], ones[0], denom[0], 2048);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(z32[0], z32[0], sigmoid[0], 2048);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(x32[0], x32[0], z32[0], 2048);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(result[0], x32[0], AscendC::RoundMode::CAST_RINT, 2048);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(2);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(2);
    tl::ascend::copy_ub_to_gm<bfloat16_t, 128, 16>(out[((cid * 4096) + (vid * 2048))], result[0], 128, 16, 128);
  }
}

void main_kernel_tiling() {
}

extern "C" void call(uint8_t* x_handle, uint8_t* z_handle, uint8_t* weight_handle, uint8_t* out_handle, aclrtStream stream) {
  uint32_t fftsLen{0};
  uint64_t fftsAddr{0};
  rtGetC2cCtrlAddr(&fftsAddr, &fftsLen);
  main_kernel_tiling();
  main_kernel<<<64, nullptr, stream>>>(x_handle, z_handle, weight_handle, out_handle, fftsAddr);
}
