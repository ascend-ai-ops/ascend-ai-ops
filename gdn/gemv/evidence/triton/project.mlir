module attributes {hacc.target = #hacc.target<"Ascend910B2">} {
  func.func @project(%arg0: memref<?xi8>, %arg1: memref<?xi8>, %arg2: memref<?xbf16> {tt.tensor_kind = 0 : i32}, %arg3: memref<?xbf16> {tt.tensor_kind = 0 : i32}, %arg4: memref<?xbf16> {tt.tensor_kind = 1 : i32}, %arg5: i32, %arg6: i32, %arg7: i32, %arg8: i32, %arg9: i32, %arg10: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, global_kernel = "local", mix_mode = "aiv", parallel_mode = "simd"} {
    %c1_i32 = arith.constant 1 : i32
    %c20_i32 = arith.constant 20 : i32
    %c0_i32 = arith.constant 0 : i32
    %c128_i32 = arith.constant 128 : i32
    %c2560 = arith.constant 2560 : index
    %c64_i32 = arith.constant 64 : i32
    %cst = arith.constant 0.000000e+00 : f32
    %0 = tensor.empty() : tensor<64xf32>
    %1 = linalg.fill ins(%cst : f32) outs(%0 : tensor<64xf32>) -> tensor<64xf32>
    %2 = arith.muli %arg8, %c64_i32 : i32
    %3 = arith.index_cast %2 : i32 to index
    %4 = arith.muli %3, %c2560 : index
    %5 = scf.for %arg11 = %c0_i32 to %c20_i32 step %c1_i32 iter_args(%arg12 = %1) -> (tensor<64xf32>)  : i32 {
      %7 = arith.muli %arg11, %c128_i32 : i32
      %8 = arith.index_cast %7 : i32 to index
      %reinterpret_cast_0 = memref.reinterpret_cast %arg2 to offset: [%8], sizes: [128], strides: [1] : memref<?xbf16> to memref<128xbf16, strided<[1], offset: ?>>
      %alloc = memref.alloc() : memref<128xbf16>
      memref.copy %reinterpret_cast_0, %alloc : memref<128xbf16, strided<[1], offset: ?>> to memref<128xbf16>
      %9 = bufferization.to_tensor %alloc restrict writable : memref<128xbf16>
      %10 = arith.extf %9 : tensor<128xbf16> to tensor<128xf32>
      %11 = arith.addi %4, %8 : index
      %reinterpret_cast_1 = memref.reinterpret_cast %arg3 to offset: [%11], sizes: [64, 128], strides: [2560, 1] : memref<?xbf16> to memref<64x128xbf16, strided<[2560, 1], offset: ?>>
      %alloc_2 = memref.alloc() : memref<64x128xbf16>
      memref.copy %reinterpret_cast_1, %alloc_2 : memref<64x128xbf16, strided<[2560, 1], offset: ?>> to memref<64x128xbf16>
      %12 = bufferization.to_tensor %alloc_2 restrict writable : memref<64x128xbf16>
      %13 = arith.extf %12 : tensor<64x128xbf16> to tensor<64x128xf32>
      %14 = tensor.empty() : tensor<64x128xf32>
      %broadcasted = linalg.broadcast ins(%10 : tensor<128xf32>) outs(%14 : tensor<64x128xf32>) dimensions = [0]
      %15 = arith.mulf %13, %broadcasted : tensor<64x128xf32>
      %reduced = linalg.reduce ins(%15 : tensor<64x128xf32>) outs(%1 : tensor<64xf32>) dimensions = [1]
        (%in: f32, %init: f32) {
          %17 = arith.addf %in, %init : f32
          linalg.yield %17 : f32
        }
      %16 = arith.addf %arg12, %reduced : tensor<64xf32>
      scf.yield %16 : tensor<64xf32>
    }
    %6 = arith.truncf %5 : tensor<64xf32> to tensor<64xbf16>
    %reinterpret_cast = memref.reinterpret_cast %arg4 to offset: [%3], sizes: [64], strides: [1] : memref<?xbf16> to memref<64xbf16, strided<[1], offset: ?>>
    bufferization.materialize_in_destination %6 in writable %reinterpret_cast : (tensor<64xbf16>, memref<64xbf16, strided<[1], offset: ?>>) -> ()
    return
  }
}
