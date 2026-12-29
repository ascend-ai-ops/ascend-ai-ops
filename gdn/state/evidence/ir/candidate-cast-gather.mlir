module attributes {hacc.target = #hacc.target<"Ascend910B2">} {
  func.func @_gather_ssm_states_kernel(%arg0: memref<?xi8>, %arg1: memref<?xi8>, %arg2: memref<?xf32> {tt.tensor_kind = 0 : i32}, %arg3: memref<?xi64> {tt.tensor_kind = 0 : i32}, %arg4: memref<?xi8> {tt.tensor_kind = 0 : i32}, %arg5: memref<?xbf16> {tt.tensor_kind = 1 : i32}, %arg6: i64, %arg7: i32, %arg8: i32, %arg9: i32, %arg10: i32, %arg11: i32, %arg12: i32, %arg13: i32, %arg14: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, global_kernel = "local", mix_mode = "aiv", parallel_mode = "simd"} {
    %c0 = arith.constant 0 : index
    %c8192_i32 = arith.constant 8192 : i32
    %c524288_i32 = arith.constant 524288 : i32
    %c0_i8 = arith.constant 0 : i8
    %cst = arith.constant 0.000000e+00 : bf16
    %0 = tensor.empty() : tensor<8192xbf16>
    %1 = linalg.fill ins(%cst : bf16) outs(%0 : tensor<8192xbf16>) -> tensor<8192xbf16>
    %2 = arith.muli %arg12, %c8192_i32 : i32
    %3 = arith.index_cast %2 : i32 to index
    %4 = arith.muli %arg13, %arg8 : i32
    %5 = arith.index_cast %4 : i32 to index
    %reinterpret_cast = memref.reinterpret_cast %arg4 to offset: [%5], sizes: [1], strides: [1] : memref<?xi8> to memref<1xi8, strided<[1], offset: ?>>
    %6 = memref.load %reinterpret_cast[%c0] {was_bool_to_int8 = true} : memref<1xi8, strided<[1], offset: ?>>
    %7 = arith.cmpi ne, %6, %c0_i8 : i8
    scf.if %7 {
      %8 = arith.muli %arg13, %arg7 : i32
      %9 = arith.index_cast %8 : i32 to index
      %reinterpret_cast_0 = memref.reinterpret_cast %arg3 to offset: [%9], sizes: [1], strides: [1] : memref<?xi64> to memref<1xi64, strided<[1], offset: ?>>
      %10 = memref.load %reinterpret_cast_0[%c0] : memref<1xi64, strided<[1], offset: ?>>
      %11 = arith.muli %10, %arg6 : i64
      %12 = arith.index_cast %11 : i64 to index
      %13 = arith.addi %12, %3 : index
      %reinterpret_cast_1 = memref.reinterpret_cast %arg2 to offset: [%13], sizes: [8192], strides: [1] : memref<?xf32> to memref<8192xf32, strided<[1], offset: ?>>
      %alloc = memref.alloc() : memref<8192xf32>
      memref.copy %reinterpret_cast_1, %alloc : memref<8192xf32, strided<[1], offset: ?>> to memref<8192xf32>
      %14 = bufferization.to_tensor %alloc restrict writable : memref<8192xf32>
      %15 = arith.muli %arg13, %c524288_i32 : i32
      %16 = arith.index_cast %15 : i32 to index
      %17 = arith.addi %16, %3 : index
      %reinterpret_cast_2 = memref.reinterpret_cast %arg5 to offset: [%17], sizes: [8192], strides: [1] : memref<?xbf16> to memref<8192xbf16, strided<[1], offset: ?>>
      %18 = arith.truncf %14 : tensor<8192xf32> to tensor<8192xbf16>
      bufferization.materialize_in_destination %18 in writable %reinterpret_cast_2 : (tensor<8192xbf16>, memref<8192xbf16, strided<[1], offset: ?>>) -> ()
    } else {
      %8 = arith.muli %arg13, %c524288_i32 : i32
      %9 = arith.index_cast %8 : i32 to index
      %10 = arith.addi %9, %3 : index
      %reinterpret_cast_0 = memref.reinterpret_cast %arg5 to offset: [%10], sizes: [8192], strides: [1] : memref<?xbf16> to memref<8192xbf16, strided<[1], offset: ?>>
      bufferization.materialize_in_destination %1 in writable %reinterpret_cast_0 : (tensor<8192xbf16>, memref<8192xbf16, strided<[1], offset: ?>>) -> ()
    }
    return
  }
}
