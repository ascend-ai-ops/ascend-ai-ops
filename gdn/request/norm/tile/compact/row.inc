{
  AscendC::PipeBarrier<PIPE_V>();
  AscendC::Brcb<float>(factors[0], inv[0], uint8_t(2), AscendC::BrcbRepeatParams(uint16_t(1), uint16_t(8)));
  AscendC::PipeBarrier<PIPE_V>();
  const AscendC::BinaryRepeatParams row{1, 1, 0, 16, 16, 1};
  AscendC::Mul(x32[0], x32[0], factors[0], uint64_t(64), uint8_t(16), row);
  AscendC::Mul(x32[64], x32[64], factors[0], uint64_t(64), uint8_t(16), row);
}
