module attributes {hacc.target = #hacc.target<"Ascend910B2">} {
  func.func @project(%arg0: memref<?xi8>, %arg1: memref<?xi8>, %arg2: memref<?xbf16> {tt.tensor_kind = 0 : i32}, %arg3: memref<?xbf16> {tt.tensor_kind = 0 : i32}, %arg4: memref<?xbf16> {tt.tensor_kind = 1 : i32}, %arg5: i32, %arg6: i32, %arg7: i32, %arg8: i32, %arg9: i32, %arg10: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, global_kernel = "local", mix_mode = "aiv", parallel_mode = "simd"} {
    %c1_i32 = arith.constant 1 : i32
    %c20_i32 = arith.constant 20 : i32
    %c0_i32 = arith.constant 0 : i32
    %cst = arith.constant 1.000000e+00 : f32
    %c128_i32 = arith.constant 128 : i32
    %c23592960 = arith.constant 23592960 : index
    %c2560 = arith.constant 2560 : index
    %c64_i32 = arith.constant 64 : i32
    %cst_0 = arith.constant 0.000000e+00 : f32
    %0 = tensor.empty() : tensor<64xf32>
    %1 = linalg.fill ins(%cst_0 : f32) outs(%0 : tensor<64xf32>) -> tensor<64xf32>
    %2 = linalg.fill ins(%cst : f32) outs(%0 : tensor<64xf32>) -> tensor<64xf32>
    %3 = arith.muli %arg8, %c64_i32 : i32
    %4 = arith.index_cast %3 : i32 to index
    %5 = arith.muli %4, %c2560 : index
    %6:2 = scf.for %arg11 = %c0_i32 to %c20_i32 step %c1_i32 iter_args(%arg12 = %1, %arg13 = %1) -> (tensor<64xf32>, tensor<64xf32>)  : i32 {
      %17 = arith.muli %arg11, %c128_i32 : i32
      %18 = arith.index_cast %17 : i32 to index
      %reinterpret_cast_1 = memref.reinterpret_cast %arg2 to offset: [%18], sizes: [128], strides: [1] : memref<?xbf16> to memref<128xbf16, strided<[1], offset: ?>>
      %alloc = memref.alloc() : memref<128xbf16>
      memref.copy %reinterpret_cast_1, %alloc : memref<128xbf16, strided<[1], offset: ?>> to memref<128xbf16>
      %19 = bufferization.to_tensor %alloc restrict writable : memref<128xbf16>
      %20 = arith.extf %19 : tensor<128xbf16> to tensor<128xf32>
      %21 = arith.addi %5, %18 : index
      %reinterpret_cast_2 = memref.reinterpret_cast %arg3 to offset: [%21], sizes: [64, 128], strides: [2560, 1] : memref<?xbf16> to memref<64x128xbf16, strided<[2560, 1], offset: ?>>
      %alloc_3 = memref.alloc() : memref<64x128xbf16>
      memref.copy %reinterpret_cast_2, %alloc_3 : memref<64x128xbf16, strided<[2560, 1], offset: ?>> to memref<64x128xbf16>
      %22 = bufferization.to_tensor %alloc_3 restrict writable : memref<64x128xbf16>
      %23 = arith.extf %22 : tensor<64x128xbf16> to tensor<64x128xf32>
      %24 = tensor.empty() : tensor<64x128xf32>
      %broadcasted = linalg.broadcast ins(%20 : tensor<128xf32>) outs(%24 : tensor<64x128xf32>) dimensions = [0]
      %25 = arith.mulf %23, %broadcasted : tensor<64x128xf32>
      %reduced = linalg.reduce ins(%25 : tensor<64x128xf32>) outs(%1 : tensor<64xf32>) dimensions = [1]
        (%in: f32, %init: f32) {
          %32 = arith.addf %in, %init : f32
          linalg.yield %32 : f32
        }
      %26 = arith.addf %arg12, %reduced : tensor<64xf32>
      %27 = arith.addi %21, %c23592960 : index
      %reinterpret_cast_4 = memref.reinterpret_cast %arg3 to offset: [%27], sizes: [64, 128], strides: [2560, 1] : memref<?xbf16> to memref<64x128xbf16, strided<[2560, 1], offset: ?>>
      %alloc_5 = memref.alloc() : memref<64x128xbf16>
      memref.copy %reinterpret_cast_4, %alloc_5 : memref<64x128xbf16, strided<[2560, 1], offset: ?>> to memref<64x128xbf16>
      %28 = bufferization.to_tensor %alloc_5 restrict writable : memref<64x128xbf16>
      %29 = arith.extf %28 : tensor<64x128xbf16> to tensor<64x128xf32>
      %30 = arith.mulf %29, %broadcasted : tensor<64x128xf32>
      %reduced_6 = linalg.reduce ins(%30 : tensor<64x128xf32>) outs(%1 : tensor<64xf32>) dimensions = [1]
        (%in: f32, %init: f32) {
          %32 = arith.addf %in, %init : f32
          linalg.yield %32 : f32
        }
      %31 = arith.addf %arg13, %reduced_6 : tensor<64xf32>
      scf.yield %26, %31 : tensor<64xf32>, tensor<64xf32>
    }
    %7 = arith.truncf %6#0 : tensor<64xf32> to tensor<64xbf16>
    %8 = arith.truncf %6#1 : tensor<64xf32> to tensor<64xbf16>
    %9 = arith.extf %7 : tensor<64xbf16> to tensor<64xf32>
    %10 = arith.extf %8 : tensor<64xbf16> to tensor<64xf32>
    %11 = arith.subf %1, %9 : tensor<64xf32>
    %12 = math.exp %11 : tensor<64xf32>
    %13 = arith.addf %12, %2 : tensor<64xf32>
    %14 = arith.divf %9, %13 : tensor<64xf32>
    %15 = arith.mulf %14, %10 : tensor<64xf32>
    %reinterpret_cast = memref.reinterpret_cast %arg4 to offset: [%4], sizes: [64], strides: [1] : memref<?xbf16> to memref<64xbf16, strided<[1], offset: ?>>
    %16 = arith.truncf %15 : tensor<64xf32> to tensor<64xbf16>
    bufferization.materialize_in_destination %16 in writable %reinterpret_cast : (tensor<64xbf16>, memref<64xbf16, strided<[1], offset: ?>>) -> ()
    return
  }
}
