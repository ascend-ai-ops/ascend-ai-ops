module attributes {hacc.target = #hacc.target<"Ascend910B2">} {
  func.func @_layer_norm_fwd_1pass_kernel_npu(%arg0: memref<?xi8>, %arg1: memref<?xi8>, %arg2: memref<?xbf16> {tt.tensor_kind = 0 : i32}, %arg3: memref<?xbf16> {tt.tensor_kind = 1 : i32}, %arg4: memref<?xbf16> {tt.tensor_kind = 0 : i32}, %arg5: memref<?xbf16> {tt.tensor_kind = 0 : i32}, %arg6: i64, %arg7: i64, %arg8: i64, %arg9: i64, %arg10: i32, %arg11: i32, %arg12: f32, %arg13: i32, %arg14: i32, %arg15: i32, %arg16: i32, %arg17: i32, %arg18: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, global_kernel = "local", mix_mode = "aiv", parallel_mode = "simd"} {
    %cst = arith.constant 0.000000e+00 : f32
    %c32_i32 = arith.constant 32 : i32
    %cst_0 = arith.constant 1.000000e+00 : f32
    %0 = tensor.empty() : tensor<32xf32>
    %1 = linalg.fill ins(%cst_0 : f32) outs(%0 : tensor<32xf32>) -> tensor<32xf32>
    %2 = tensor.empty() : tensor<32x128xf32>
    %3 = linalg.fill ins(%cst_0 : f32) outs(%2 : tensor<32x128xf32>) -> tensor<32x128xf32>
    %4 = linalg.fill ins(%cst : f32) outs(%2 : tensor<32x128xf32>) -> tensor<32x128xf32>
    %5 = arith.index_cast %arg7 : i64 to index
    %6 = arith.index_cast %arg8 : i64 to index
    %7 = arith.index_cast %arg6 : i64 to index
    %8 = arith.muli %arg17, %arg11 : i32
    %9 = arith.index_cast %8 : i32 to index
    %10 = arith.muli %arg16, %c32_i32 : i32
    %11 = arith.index_cast %10 : i32 to index
    %reinterpret_cast = memref.reinterpret_cast %arg4 to offset: [%9], sizes: [128], strides: [1] : memref<?xbf16> to memref<128xbf16, strided<[1], offset: ?>>
    %alloc = memref.alloc() : memref<128xbf16>
    memref.copy %reinterpret_cast, %alloc : memref<128xbf16, strided<[1], offset: ?>> to memref<128xbf16>
    %12 = bufferization.to_tensor %alloc restrict writable : memref<128xbf16>
    %13 = arith.extf %12 : tensor<128xbf16> to tensor<128xf32>
    %14 = arith.muli %11, %7 : index
    %15 = arith.addi %14, %9 : index
    %reinterpret_cast_1 = memref.reinterpret_cast %arg2 to offset: [%15], sizes: [32, 128], strides: [%7, 1] : memref<?xbf16> to memref<32x128xbf16, strided<[?, 1], offset: ?>>
    %alloc_2 = memref.alloc() : memref<32x128xbf16>
    memref.copy %reinterpret_cast_1, %alloc_2 : memref<32x128xbf16, strided<[?, 1], offset: ?>> to memref<32x128xbf16>
    %16 = bufferization.to_tensor %alloc_2 restrict writable : memref<32x128xbf16>
    %17 = arith.extf %16 : tensor<32x128xbf16> to tensor<32x128xf32>
    %18 = arith.muli %11, %6 : index
    %19 = arith.addi %18, %9 : index
    %reinterpret_cast_3 = memref.reinterpret_cast %arg5 to offset: [%19], sizes: [32, 128], strides: [%6, 1] : memref<?xbf16> to memref<32x128xbf16, strided<[?, 1], offset: ?>>
    %alloc_4 = memref.alloc() : memref<32x128xbf16>
    memref.copy %reinterpret_cast_3, %alloc_4 : memref<32x128xbf16, strided<[?, 1], offset: ?>> to memref<32x128xbf16>
    %20 = bufferization.to_tensor %alloc_4 restrict writable : memref<32x128xbf16>
    %21 = arith.extf %20 : tensor<32x128xbf16> to tensor<32x128xf32>
    %22 = arith.mulf %17, %17 : tensor<32x128xf32>
    %23 = linalg.fill ins(%cst : f32) outs(%0 : tensor<32xf32>) -> tensor<32xf32>
    %reduced = linalg.reduce ins(%22 : tensor<32x128xf32>) outs(%23 : tensor<32xf32>) dimensions = [1]
      (%in: f32, %init: f32) {
        %42 = arith.addf %in, %init : f32
        linalg.yield %42 : f32
      }
    %24 = arith.sitofp %arg11 : i32 to f32
    %25 = linalg.fill ins(%24 : f32) outs(%0 : tensor<32xf32>) -> tensor<32xf32>
    %26 = arith.divf %reduced, %25 : tensor<32xf32>
    %27 = linalg.fill ins(%arg12 : f32) outs(%0 : tensor<32xf32>) -> tensor<32xf32>
    %28 = arith.addf %26, %27 : tensor<32xf32>
    %29 = math.sqrt %28 : tensor<32xf32>
    %30 = arith.divf %1, %29 : tensor<32xf32>
    %broadcasted = linalg.broadcast ins(%30 : tensor<32xf32>) outs(%2 : tensor<32x128xf32>) dimensions = [1]
    %31 = arith.mulf %17, %broadcasted : tensor<32x128xf32>
    %broadcasted_5 = linalg.broadcast ins(%13 : tensor<128xf32>) outs(%2 : tensor<32x128xf32>) dimensions = [0]
    %32 = arith.mulf %31, %broadcasted_5 : tensor<32x128xf32>
    %33 = arith.subf %4, %21 : tensor<32x128xf32>
    %34 = math.exp %33 : tensor<32x128xf32>
    %35 = arith.addf %34, %3 : tensor<32x128xf32>
    %36 = arith.divf %3, %35 : tensor<32x128xf32>
    %37 = arith.mulf %21, %36 : tensor<32x128xf32>
    %38 = arith.mulf %32, %37 : tensor<32x128xf32>
    %39 = arith.muli %11, %5 : index
    %40 = arith.addi %39, %9 : index
    %reinterpret_cast_6 = memref.reinterpret_cast %arg3 to offset: [%40], sizes: [32, 128], strides: [%5, 1] : memref<?xbf16> to memref<32x128xbf16, strided<[?, 1], offset: ?>>
    %41 = arith.truncf %38 : tensor<32x128xf32> to tensor<32x128xbf16>
    bufferization.materialize_in_destination %41 in writable %reinterpret_cast_6 : (tensor<32x128xbf16>, memref<32x128xbf16, strided<[?, 1], offset: ?>>) -> ()
    return
  }
}
