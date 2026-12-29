{
  AscendC::PipeBarrier<PIPE_V>();
  const AscendC::BinaryRepeatParams rp{1, 1, 1, 16, 16, 0};
  AscendC::Mul(x32[0], x32[0], w32[0], uint64_t(64), uint8_t(16), rp);
  AscendC::Mul(x32[64], x32[64], w32[64], uint64_t(64), uint8_t(16), rp);
}
