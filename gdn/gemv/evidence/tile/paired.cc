#include "tl_templates/ascend/common.h"
#include "acl/acl.h"
#include <runtime/rt_ffts.h>
using namespace Catlass;
using uint = unsigned int;
using uchar = unsigned char;
using ushort = unsigned short;

extern "C" __global__ __aicore__ void main_kernel( GM_ADDR x_handle,  GM_ADDR A_handle,  GM_ADDR y_handle, uint64_t fftsAddr) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
  AscendC::TPipe pipe;

  AscendC::GlobalTensor<bfloat16_t> x;
  x.SetGlobalBuffer((__gm__ bfloat16_t*)x_handle);
  AscendC::GlobalTensor<bfloat16_t> A;
  A.SetGlobalBuffer((__gm__ bfloat16_t*)A_handle);
  AscendC::GlobalTensor<bfloat16_t> y;
  y.SetGlobalBuffer((__gm__ bfloat16_t*)y_handle);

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
  auto gate = ascend_ub.GetWithOffset<float>(64, 0);
  auto up = ascend_ub.GetWithOffset<float>(64, 256);
  auto partial = ascend_ub.GetWithOffset<float>(64, 512);
  auto x_ub = ascend_ub.GetWithOffset<bfloat16_t>(128, 768);
  auto x_32_ub = ascend_ub.GetWithOffset<float>(128, 1024);
  auto A_ub = ascend_ub.GetWithOffset<bfloat16_t>(8192, 1536);
  auto A_32_ub = ascend_ub.GetWithOffset<float>(8192, 17920);
  auto tmp_ub = ascend_ub.GetWithOffset<uint8_t>(16384, 50688);
  auto rounded = ascend_ub.GetWithOffset<bfloat16_t>(64, 67072);
  auto zero = ascend_ub.GetWithOffset<float>(64, 67200);
  auto temp = ascend_ub.GetWithOffset<float>(64, 67456);
  auto vid = AscendC::GetSubBlockIdx();
  if ASCEND_IS_AIV {
    tl::ascend::Fill<float>(gate[0], 0.000000e+00f, 64);
    tl::ascend::Fill<float>(up[0], 0.000000e+00f, 64);
    for (int32_t bk = 0; bk < 20; ++bk) {
      tl::ascend::copy_gm_to_ub<bfloat16_t, 128, 1>(x_ub[0], x[(bk * 128)], 2560, 1, 128, bfloat16_t(0.000000e+00f));
      AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(1);
      AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(1);
      AscendC::Cast(x_32_ub[0], x_ub[0], AscendC::RoundMode::CAST_NONE, 128);
      AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(6);
      AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(6);
      tl::ascend::copy_gm_to_ub<bfloat16_t, 128, 64>(A_ub[0], A[(((cid * 327680) + (vid * 163840)) + (bk * 128))], 2560, 64, 128, bfloat16_t(0.000000e+00f));
      AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(2);
      AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(2);
      AscendC::Cast(A_32_ub[0], A_ub[0], AscendC::RoundMode::CAST_NONE, 8192);
      for (int32_t i = 0; i < 64; ++i) {
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(A_32_ub[(i * 128)], A_32_ub[(i * 128)], x_32_ub[0], 128);
      }
      AscendC::PipeBarrier<PIPE_V>();
      tl::ascend::reduce_sum<float,  64,  128,  -1>(partial[0], A_32_ub[0], tmp_ub[0], true);
      AscendC::PipeBarrier<PIPE_V>();
      AscendC::Add(gate[0], gate[0], partial[0], 64);
      AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(3);
      AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(3);
      tl::ascend::copy_gm_to_ub<bfloat16_t, 128, 64>(A_ub[0], A[((((cid * 327680) + (vid * 163840)) + (bk * 128)) + 23592960)], 2560, 64, 128, bfloat16_t(0.000000e+00f));
      AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(4);
      AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(4);
      AscendC::Cast(A_32_ub[0], A_ub[0], AscendC::RoundMode::CAST_NONE, 8192);
      for (int32_t j = 0; j < 64; ++j) {
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(A_32_ub[(j * 128)], A_32_ub[(j * 128)], x_32_ub[0], 128);
      }
      AscendC::PipeBarrier<PIPE_V>();
      tl::ascend::reduce_sum<float,  64,  128,  -1>(partial[0], A_32_ub[0], tmp_ub[0], true);
      AscendC::PipeBarrier<PIPE_V>();
      AscendC::Add(up[0], up[0], partial[0], 64);
    }
    AscendC::Cast(rounded[0], gate[0], AscendC::RoundMode::CAST_RINT, 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(gate[0], rounded[0], AscendC::RoundMode::CAST_NONE, 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(rounded[0], up[0], AscendC::RoundMode::CAST_RINT, 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(up[0], rounded[0], AscendC::RoundMode::CAST_NONE, 64);
    tl::ascend::Fill<float>(zero[0], 0.000000e+00f, 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Sub(temp[0], zero[0], gate[0], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Exp(temp[0], temp[0], 64);
    AscendC::PipeBarrier<PIPE_V>();
    {
    AscendC::Adds(temp[0], temp[0], 1.000000e+00f, 64);
    }
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Div(temp[0], gate[0], temp[0], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(partial[0], temp[0], up[0], 64);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(rounded[0], partial[0], AscendC::RoundMode::CAST_RINT, 64);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(2);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(2);
    tl::ascend::copy_ub_to_gm<bfloat16_t, 64>(y[((cid * 128) + (vid * 64))], rounded[0], 9216, 1, 64);
  }
}

void main_kernel_tiling() {
}

extern "C" void call(uint8_t* x_handle, uint8_t* A_handle, uint8_t* y_handle, aclrtStream stream) {
  uint32_t fftsLen{0};
  uint64_t fftsAddr{0};
  rtGetC2cCtrlAddr(&fftsAddr, &fftsLen);
  main_kernel_tiling();
  main_kernel<<<72, nullptr, stream>>>(x_handle, A_handle, y_handle, fftsAddr);
}
