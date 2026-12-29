#map = affine_map<(d0, d1) -> (d0, d1)>
#map1 = affine_map<(d0, d1) -> (d0)>
#map2 = affine_map<(d0, d1) -> (d1)>
module attributes {hacc.target = #hacc.target<"Ascend910B2">, tt.full_row_copy} {
  func.func @_layer_norm_fwd_1pass_kernel_npu(%arg0: memref<?xi8>, %arg1: memref<?xi8>, %arg2: memref<?xbf16> {tt.tensor_kind = 0 : i32}, %arg3: memref<?xbf16> {tt.tensor_kind = 1 : i32}, %arg4: memref<?xbf16> {tt.tensor_kind = 0 : i32}, %arg5: memref<?xbf16> {tt.tensor_kind = 0 : i32}, %arg6: i64, %arg7: i64, %arg8: i64, %arg9: i64, %arg10: i32, %arg11: i32, %arg12: f32, %arg13: i32, %arg14: i32, %arg15: i32, %arg16: i32, %arg17: i32, %arg18: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, global_kernel = "local", mix_mode = "aiv", parallel_mode = "simd"} {
    %cst = arith.constant 1.000000e+00 : f32
    %cst_0 = arith.constant 0.000000e+00 : bf16
    %c128 = arith.constant 128 : index
    %c32_i32 = arith.constant 32 : i32
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %c64 = arith.constant 64 : index
    %c64_i32 = arith.constant 64 : i32
    %cst_1 = arith.constant 0.000000e+00 : f32
    %0 = tensor.empty() : tensor<64x128xf32>
    %1 = linalg.fill ins(%cst_1 : f32) outs(%0 : tensor<64x128xf32>) -> tensor<64x128xf32>
    %2 = tensor.empty() : tensor<64xf32>
    %3 = linalg.fill ins(%cst : f32) outs(%2 : tensor<64xf32>) -> tensor<64xf32>
    %4 = tensor.empty() : tensor<64x128xbf16>
    %5 = linalg.fill ins(%cst_0 : bf16) outs(%4 : tensor<64x128xbf16>) -> tensor<64x128xbf16>
    %6 = linalg.fill ins(%cst : f32) outs(%0 : tensor<64x128xf32>) -> tensor<64x128xf32>
    %7 = arith.index_cast %arg7 : i64 to index
    %8 = arith.index_cast %arg6 : i64 to index
    %9 = arith.muli %arg17, %arg11 : i32
    %10 = arith.index_cast %9 : i32 to index
    %11 = arith.muli %arg16, %c64_i32 : i32
    %12 = arith.index_cast %11 : i32 to index
    %reinterpret_cast = memref.reinterpret_cast %arg4 to offset: [%10], sizes: [128], strides: [1] : memref<?xbf16> to memref<128xbf16, strided<[1], offset: ?>>
    %alloc = memref.alloc() : memref<128xbf16>
    %13 = arith.index_cast %arg11 : i32 to index
    %14 = arith.maxsi %13, %c0 : index
    %15 = arith.minsi %14, %c128 : index
    %16 = arith.cmpi slt, %15, %c128 : index
    scf.if %16 {
      linalg.fill ins(%cst_0 : bf16) outs(%alloc : memref<128xbf16>)
    } {hivm.unlikely_condition}
    %subview = memref.subview %reinterpret_cast[0] [%15] [1] : memref<128xbf16, strided<[1], offset: ?>> to memref<?xbf16, strided<[1], offset: ?>>
    %subview_2 = memref.subview %alloc[0] [%15] [1] : memref<128xbf16> to memref<?xbf16, strided<[1]>>
    memref.copy %subview, %subview_2 : memref<?xbf16, strided<[1], offset: ?>> to memref<?xbf16, strided<[1]>>
    %17 = bufferization.to_tensor %alloc restrict writable : memref<128xbf16>
    %18 = arith.extf %17 : tensor<128xbf16> to tensor<128xf32>
    %19 = arith.muli %12, %8 : index
    %20 = arith.addi %19, %10 : index
    %reinterpret_cast_3 = memref.reinterpret_cast %arg2 to offset: [%20], sizes: [64, 128], strides: [%8, 1] : memref<?xbf16> to memref<64x128xbf16, strided<[?, 1], offset: ?>>
    %alloc_4 = memref.alloc() : memref<64x128xbf16>
    %21 = arith.addi %12, %c64 : index
    %22 = arith.index_cast %arg10 : i32 to index
    %23 = arith.maxsi %12, %22 : index
    %24 = arith.minsi %21, %23 : index
    %25 = arith.subi %24, %12 : index
    %26 = arith.minsi %25, %c64 : index
    %27 = arith.maxsi %26, %c0 : index
    %28 = arith.minsi %15, %c128 : index
    %29 = arith.maxsi %28, %c0 : index
    %30 = arith.cmpi slt, %27, %c64 : index
    %31 = arith.cmpi slt, %29, %c128 : index
    %32 = arith.ori %30, %31 : i1
    scf.if %32 {
      linalg.fill ins(%cst_0 : bf16) outs(%alloc_4 : memref<64x128xbf16>)
    } {hivm.unlikely_condition}
    %subview_5 = memref.subview %reinterpret_cast_3[0, 0] [%27, %29] [1, 1] : memref<64x128xbf16, strided<[?, 1], offset: ?>> to memref<?x?xbf16, strided<[?, 1], offset: ?>>
    %subview_6 = memref.subview %alloc_4[0, 0] [%27, %29] [1, 1] : memref<64x128xbf16> to memref<?x?xbf16, strided<[128, 1]>>
    memref.copy %subview_5, %subview_6 : memref<?x?xbf16, strided<[?, 1], offset: ?>> to memref<?x?xbf16, strided<[128, 1]>>
    %33 = bufferization.to_tensor %alloc_4 restrict writable : memref<64x128xbf16>
    %34 = arith.extf %33 : tensor<64x128xbf16> to tensor<64x128xf32>
    %35 = arith.minsi %27, %c64 : index
    %alloc_7 = memref.alloc() : memref<64x128xbf16>
    %c128_8 = arith.constant 128 : index
    %36 = arith.cmpi eq, %15, %c128_8 : index
    scf.if %36 {
      scf.for %arg19 = %c0 to %35 step %c1 {
        %58 = arith.index_cast %arg19 : index to i32
        %59 = arith.addi %11, %58 : i32
        %60 = arith.divsi %59, %c32_i32 : i32
        %61 = arith.extsi %60 : i32 to i64
        %62 = arith.muli %61, %arg9 : i64
        %63 = arith.remsi %59, %c32_i32 : i32
        %64 = arith.extsi %63 : i32 to i64
        %65 = arith.muli %64, %arg8 : i64
        %66 = arith.addi %62, %65 : i64
        %67 = arith.index_cast %66 : i64 to index
        %68 = arith.addi %67, %10 : index
        %reinterpret_cast_14 = memref.reinterpret_cast %arg5 to offset: [%68], sizes: [1, 128], strides: [128, 1] : memref<?xbf16> to memref<1x128xbf16, strided<[128, 1], offset: ?>>
        %subview_15 = memref.subview %alloc_7[%arg19, 0] [1, 128] [1, 1] : memref<64x128xbf16> to memref<1x128xbf16, strided<[128, 1], offset: ?>>
        %subview_16 = memref.subview %reinterpret_cast_14[0, 0] [1, %15] [1, 1] : memref<1x128xbf16, strided<[128, 1], offset: ?>> to memref<1x?xbf16, strided<[128, 1], offset: ?>>
        %subview_17 = memref.subview %subview_15[0, 0] [1, %15] [1, 1] : memref<1x128xbf16, strided<[128, 1], offset: ?>> to memref<1x?xbf16, strided<[128, 1], offset: ?>>
        memref.copy %reinterpret_cast_14, %subview_15 : memref<1x128xbf16, strided<[128, 1], offset: ?>> to memref<1x128xbf16, strided<[128, 1], offset: ?>>
      } {ExtractedLoadOrStore, hivm.parallel_loop}
    } else {
      scf.for %arg19 = %c0 to %35 step %c1 {
        %58 = arith.index_cast %arg19 : index to i32
        %59 = arith.addi %11, %58 : i32
        %60 = arith.divsi %59, %c32_i32 : i32
        %61 = arith.extsi %60 : i32 to i64
        %62 = arith.muli %61, %arg9 : i64
        %63 = arith.remsi %59, %c32_i32 : i32
        %64 = arith.extsi %63 : i32 to i64
        %65 = arith.muli %64, %arg8 : i64
        %66 = arith.addi %62, %65 : i64
        %67 = arith.index_cast %66 : i64 to index
        %68 = arith.addi %67, %10 : index
        %reinterpret_cast_14 = memref.reinterpret_cast %arg5 to offset: [%68], sizes: [1, 128], strides: [128, 1] : memref<?xbf16> to memref<1x128xbf16, strided<[128, 1], offset: ?>>
        %subview_15 = memref.subview %alloc_7[%arg19, 0] [1, 128] [1, 1] : memref<64x128xbf16> to memref<1x128xbf16, strided<[128, 1], offset: ?>>
        %subview_16 = memref.subview %reinterpret_cast_14[0, 0] [1, %15] [1, 1] : memref<1x128xbf16, strided<[128, 1], offset: ?>> to memref<1x?xbf16, strided<[128, 1], offset: ?>>
        %subview_17 = memref.subview %subview_15[0, 0] [1, %15] [1, 1] : memref<1x128xbf16, strided<[128, 1], offset: ?>> to memref<1x?xbf16, strided<[128, 1], offset: ?>>
        memref.copy %subview_16, %subview_17 : memref<1x?xbf16, strided<[128, 1], offset: ?>> to memref<1x?xbf16, strided<[128, 1], offset: ?>>
      } {ExtractedLoadOrStore, hivm.parallel_loop}
    }
    %37 = bufferization.to_tensor %alloc_7 restrict writable : memref<64x128xbf16>
    %extracted_slice = tensor.extract_slice %37[0, 0] [%27, %29] [1, 1] : tensor<64x128xbf16> to tensor<?x?xbf16>
    %inserted_slice = tensor.insert_slice %extracted_slice into %5[0, 0] [%27, %29] [1, 1] : tensor<?x?xbf16> into tensor<64x128xbf16>
    %38 = arith.extf %inserted_slice : tensor<64x128xbf16> to tensor<64x128xf32>
    %extracted_slice_9 = tensor.extract_slice %34[0, 0] [64, %15] [1, 1] : tensor<64x128xf32> to tensor<64x?xf32>
    %inserted_slice_10 = tensor.insert_slice %extracted_slice_9 into %1[0, 0] [64, %15] [1, 1] : tensor<64x?xf32> into tensor<64x128xf32>
    %39 = arith.mulf %inserted_slice_10, %inserted_slice_10 : tensor<64x128xf32>
    %40 = linalg.fill ins(%cst_1 : f32) outs(%2 : tensor<64xf32>) -> tensor<64xf32>
    %reduced = linalg.reduce ins(%39 : tensor<64x128xf32>) outs(%40 : tensor<64xf32>) dimensions = [1]
      (%in: f32, %init: f32) {
        %58 = arith.addf %in, %init : f32
        linalg.yield %58 : f32
      }
    %41 = arith.sitofp %arg11 : i32 to f32
    %42 = linalg.fill ins(%41 : f32) outs(%2 : tensor<64xf32>) -> tensor<64xf32>
    %43 = arith.divf %reduced, %42 : tensor<64xf32>
    %44 = linalg.fill ins(%arg12 : f32) outs(%2 : tensor<64xf32>) -> tensor<64xf32>
    %45 = arith.addf %43, %44 : tensor<64xf32>
    %46 = math.sqrt %45 : tensor<64xf32>
    %47 = arith.divf %3, %46 : tensor<64xf32>
    %48 = linalg.generic {indexing_maps = [#map, #map1, #map2, #map], iterator_types = ["parallel", "parallel"]} ins(%34, %47, %18 : tensor<64x128xf32>, tensor<64xf32>, tensor<128xf32>) outs(%0 : tensor<64x128xf32>) {
    ^bb0(%in: f32, %in_14: f32, %in_15: f32, %out: f32):
      %58 = arith.mulf %in, %in_14 : f32
      %59 = arith.mulf %58, %in_15 : f32
      linalg.yield %59 : f32
    } -> tensor<64x128xf32>
    %49 = arith.subf %1, %38 : tensor<64x128xf32>
    %50 = math.exp %49 : tensor<64x128xf32>
    %51 = arith.addf %50, %6 : tensor<64x128xf32>
    %52 = arith.divf %6, %51 : tensor<64x128xf32>
    %53 = arith.mulf %38, %52 : tensor<64x128xf32>
    %54 = arith.mulf %48, %53 : tensor<64x128xf32>
    %55 = arith.muli %12, %7 : index
    %56 = arith.addi %55, %10 : index
    %reinterpret_cast_11 = memref.reinterpret_cast %arg3 to offset: [%56], sizes: [64, 128], strides: [%7, 1] : memref<?xbf16> to memref<64x128xbf16, strided<[?, 1], offset: ?>>
    %57 = arith.truncf %54 : tensor<64x128xf32> to tensor<64x128xbf16>
    %extracted_slice_12 = tensor.extract_slice %57[0, 0] [%27, %29] [1, 1] : tensor<64x128xbf16> to tensor<?x?xbf16>
    %subview_13 = memref.subview %reinterpret_cast_11[0, 0] [%27, %29] [1, 1] : memref<64x128xbf16, strided<[?, 1], offset: ?>> to memref<?x?xbf16, strided<[?, 1], offset: ?>>
    bufferization.materialize_in_destination %extracted_slice_12 in writable %subview_13 : (tensor<?x?xbf16>, memref<?x?xbf16, strided<[?, 1], offset: ?>>) -> ()
    return
  }
}
