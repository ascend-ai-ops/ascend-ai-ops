module attributes {hacc.target = #hacc.target<"Ascend910B2">} {
  func.func @activate(%arg0: memref<?xi8>, %arg1: memref<?xi8>, %arg2: memref<?xbf16> {tt.tensor_kind = 0 : i32}, %arg3: memref<?xbf16> {tt.tensor_kind = 1 : i32}, %arg4: i32, %arg5: i32, %arg6: i32, %arg7: i32, %arg8: i32, %arg9: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, global_kernel = "local", mix_mode = "aiv", parallel_mode = "simd"} {
    %cst = arith.constant 1.000000e+00 : f32
    %c9216 = arith.constant 9216 : index
    %c64_i32 = arith.constant 64 : i32
    %cst_0 = arith.constant 0.000000e+00 : f32
    %0 = tensor.empty() : tensor<64xf32>
    %1 = linalg.fill ins(%cst_0 : f32) outs(%0 : tensor<64xf32>) -> tensor<64xf32>
    %2 = linalg.fill ins(%cst : f32) outs(%0 : tensor<64xf32>) -> tensor<64xf32>
    %3 = arith.muli %arg7, %c64_i32 : i32
    %4 = arith.index_cast %3 : i32 to index
    %reinterpret_cast = memref.reinterpret_cast %arg2 to offset: [%4], sizes: [64], strides: [1] : memref<?xbf16> to memref<64xbf16, strided<[1], offset: ?>>
    %alloc = memref.alloc() : memref<64xbf16>
    memref.copy %reinterpret_cast, %alloc : memref<64xbf16, strided<[1], offset: ?>> to memref<64xbf16>
    %5 = bufferization.to_tensor %alloc restrict writable : memref<64xbf16>
    %6 = arith.extf %5 : tensor<64xbf16> to tensor<64xf32>
    %7 = arith.addi %4, %c9216 : index
    %reinterpret_cast_1 = memref.reinterpret_cast %arg2 to offset: [%7], sizes: [64], strides: [1] : memref<?xbf16> to memref<64xbf16, strided<[1], offset: ?>>
    %alloc_2 = memref.alloc() : memref<64xbf16>
    memref.copy %reinterpret_cast_1, %alloc_2 : memref<64xbf16, strided<[1], offset: ?>> to memref<64xbf16>
    %8 = bufferization.to_tensor %alloc_2 restrict writable : memref<64xbf16>
    %9 = arith.extf %8 : tensor<64xbf16> to tensor<64xf32>
    %10 = arith.subf %1, %6 : tensor<64xf32>
    %11 = math.exp %10 : tensor<64xf32>
    %12 = arith.addf %11, %2 : tensor<64xf32>
    %13 = arith.divf %6, %12 : tensor<64xf32>
    %14 = arith.mulf %13, %9 : tensor<64xf32>
    %reinterpret_cast_3 = memref.reinterpret_cast %arg3 to offset: [%4], sizes: [64], strides: [1] : memref<?xbf16> to memref<64xbf16, strided<[1], offset: ?>>
    %15 = arith.truncf %14 : tensor<64xf32> to tensor<64xbf16>
    bufferization.materialize_in_destination %15 in writable %reinterpret_cast_3 : (tensor<64xbf16>, memref<64xbf16, strided<[1], offset: ?>>) -> ()
    return
  }
}
