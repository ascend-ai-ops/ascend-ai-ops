module attributes {hacc.target = #hacc.target<"Ascend910B2">} {
  func.func @_gather_ssm_states_kernel(%arg0: memref<?xi8>, %arg1: memref<?xi8>, %arg2: memref<?xf32> {tt.tensor_kind = 0 : i32}, %arg3: memref<?xi64> {tt.tensor_kind = 0 : i32}, %arg4: memref<?xi8> {tt.tensor_kind = 0 : i32}, %arg5: memref<?xbf16> {tt.tensor_kind = 1 : i32}, %arg6: i64, %arg7: i32, %arg8: i32, %arg9: i32, %arg10: i32, %arg11: i32, %arg12: i32, %arg13: i32, %arg14: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, global_kernel = "local", mix_mode = "aiv", parallel_mode = "simd"} {
    %c0 = arith.constant 0 : index
    %c8192_i32 = arith.constant 8192 : i32
    %c524288_i32 = arith.constant 524288 : i32
    %c0_i8 = arith.constant 0 : i8
    %0 = arith.muli %arg12, %c8192_i32 : i32
    %1 = arith.index_cast %0 : i32 to index
    %2 = arith.muli %arg13, %arg8 : i32
    %3 = arith.index_cast %2 : i32 to index
    %reinterpret_cast = memref.reinterpret_cast %arg4 to offset: [%3], sizes: [1], strides: [1] : memref<?xi8> to memref<1xi8, strided<[1], offset: ?>>
    %4 = memref.load %reinterpret_cast[%c0] {was_bool_to_int8 = true} : memref<1xi8, strided<[1], offset: ?>>
    %5 = arith.cmpi ne, %4, %c0_i8 : i8
    scf.if %5 {
      %6 = arith.muli %arg13, %arg7 : i32
      %7 = arith.index_cast %6 : i32 to index
      %reinterpret_cast_0 = memref.reinterpret_cast %arg3 to offset: [%7], sizes: [1], strides: [1] : memref<?xi64> to memref<1xi64, strided<[1], offset: ?>>
      %8 = memref.load %reinterpret_cast_0[%c0] : memref<1xi64, strided<[1], offset: ?>>
      %9 = arith.muli %8, %arg6 : i64
      %10 = arith.index_cast %9 : i64 to index
      %11 = arith.addi %10, %1 : index
      %reinterpret_cast_1 = memref.reinterpret_cast %arg2 to offset: [%11], sizes: [8192], strides: [1] : memref<?xf32> to memref<8192xf32, strided<[1], offset: ?>>
      %alloc = memref.alloc() : memref<8192xf32>
      memref.copy %reinterpret_cast_1, %alloc : memref<8192xf32, strided<[1], offset: ?>> to memref<8192xf32>
      %12 = bufferization.to_tensor %alloc restrict writable : memref<8192xf32>
      %13 = arith.muli %arg13, %c524288_i32 : i32
      %14 = arith.index_cast %13 : i32 to index
      %15 = arith.addi %14, %1 : index
      %reinterpret_cast_2 = memref.reinterpret_cast %arg5 to offset: [%15], sizes: [8192], strides: [1] : memref<?xbf16> to memref<8192xbf16, strided<[1], offset: ?>>
      %16 = arith.truncf %12 : tensor<8192xf32> to tensor<8192xbf16>
      bufferization.materialize_in_destination %16 in writable %reinterpret_cast_2 : (tensor<8192xbf16>, memref<8192xbf16, strided<[1], offset: ?>>) -> ()
    } else {
      %6 = tensor.empty() : tensor<8192xbf16>
      %cst = arith.constant 0.000000e+00 : bf16
      %7 = linalg.fill ins(%cst : bf16) outs(%6 : tensor<8192xbf16>) -> tensor<8192xbf16>
      %8 = arith.muli %arg13, %c524288_i32 : i32
      %9 = arith.index_cast %8 : i32 to index
      %10 = arith.addi %9, %1 : index
      %reinterpret_cast_0 = memref.reinterpret_cast %arg5 to offset: [%10], sizes: [8192], strides: [1] : memref<?xbf16> to memref<8192xbf16, strided<[1], offset: ?>>
      bufferization.materialize_in_destination %7 in writable %reinterpret_cast_0 : (tensor<8192xbf16>, memref<8192xbf16, strided<[1], offset: ?>>) -> ()
    }
    return
  }
}
