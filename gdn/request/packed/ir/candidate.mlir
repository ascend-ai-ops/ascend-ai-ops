module attributes {hacc.target = #hacc.target<"Ascend910B2">} {
  func.func @_prepare_ba_core_kernel(%arg0: memref<?xi8>, %arg1: memref<?xi8>, %arg2: memref<?xbf16> {tt.tensor_kind = 1 : i32}, %arg3: memref<?xbf16> {tt.tensor_kind = 1 : i32}, %arg4: memref<?xbf16> {tt.tensor_kind = 1 : i32}, %arg5: memref<?xbf16> {tt.tensor_kind = 0 : i32}, %arg6: i32, %arg7: i32, %arg8: i32, %arg9: i32, %arg10: i32, %arg11: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, global_kernel = "local", mix_mode = "aiv", parallel_mode = "simd"} {
    %c32 = arith.constant 32 : index
    %c64 = arith.constant 64 : index
    %c2_i32 = arith.constant 2 : i32
    %c8192_i32 = arith.constant 8192 : i32
    %cst = arith.constant 0.000000e+00 : bf16
    %0 = tensor.empty() : tensor<8192xbf16>
    %1 = linalg.fill ins(%cst : bf16) outs(%0 : tensor<8192xbf16>) -> tensor<8192xbf16>
    %2 = arith.muli %arg9, %c2_i32 : i32
    %3 = arith.index_cast %2 : i32 to index
    %4 = arith.muli %3, %c64 : index
    %5 = arith.muli %3, %c32 : index
    %reinterpret_cast = memref.reinterpret_cast %arg2 to offset: [%5], sizes: [2, 32], strides: [32, 1] : memref<?xbf16> to memref<2x32xbf16, strided<[32, 1], offset: ?>>
    %reinterpret_cast_0 = memref.reinterpret_cast %arg5 to offset: [%4], sizes: [2, 32], strides: [64, 1] : memref<?xbf16> to memref<2x32xbf16, strided<[64, 1], offset: ?>>
    %alloc = memref.alloc() : memref<2x32xbf16>
    memref.copy %reinterpret_cast_0, %alloc : memref<2x32xbf16, strided<[64, 1], offset: ?>> to memref<2x32xbf16>
    %6 = bufferization.to_tensor %alloc restrict writable : memref<2x32xbf16>
    bufferization.materialize_in_destination %6 in writable %reinterpret_cast : (tensor<2x32xbf16>, memref<2x32xbf16, strided<[32, 1], offset: ?>>) -> ()
    %reinterpret_cast_1 = memref.reinterpret_cast %arg3 to offset: [%5], sizes: [2, 32], strides: [32, 1] : memref<?xbf16> to memref<2x32xbf16, strided<[32, 1], offset: ?>>
    %7 = arith.addi %4, %c32 : index
    %reinterpret_cast_2 = memref.reinterpret_cast %arg5 to offset: [%7], sizes: [2, 32], strides: [64, 1] : memref<?xbf16> to memref<2x32xbf16, strided<[64, 1], offset: ?>>
    %alloc_3 = memref.alloc() : memref<2x32xbf16>
    memref.copy %reinterpret_cast_2, %alloc_3 : memref<2x32xbf16, strided<[64, 1], offset: ?>> to memref<2x32xbf16>
    %8 = bufferization.to_tensor %alloc_3 restrict writable : memref<2x32xbf16>
    bufferization.materialize_in_destination %8 in writable %reinterpret_cast_1 : (tensor<2x32xbf16>, memref<2x32xbf16, strided<[32, 1], offset: ?>>) -> ()
    %9 = arith.muli %arg9, %c8192_i32 : i32
    %10 = arith.index_cast %9 : i32 to index
    %reinterpret_cast_4 = memref.reinterpret_cast %arg4 to offset: [%10], sizes: [8192], strides: [1] : memref<?xbf16> to memref<8192xbf16, strided<[1], offset: ?>>
    bufferization.materialize_in_destination %1 in writable %reinterpret_cast_4 : (tensor<8192xbf16>, memref<8192xbf16, strided<[1], offset: ?>>) -> ()
    return
  }
}
