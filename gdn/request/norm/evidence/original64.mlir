module attributes {hacc.target = #hacc.target<"Ascend910B2">, tt.full_row_copy} {
  func.func @_layer_norm_fwd_1pass_kernel_npu(%arg0: memref<?xi8>, %arg1: memref<?xi8>, %arg2: memref<?xbf16> {tt.tensor_kind = 0 : i32}, %arg3: memref<?xbf16> {tt.tensor_kind = 1 : i32}, %arg4: memref<?xbf16> {tt.tensor_kind = 0 : i32}, %arg5: memref<?xbf16> {tt.tensor_kind = 0 : i32}, %arg6: memref<?xf32> {tt.tensor_kind = 1 : i32}, %arg7: i64, %arg8: i64, %arg9: i64, %arg10: i64, %arg11: i32, %arg12: i32, %arg13: f32, %arg14: i32, %arg15: i32, %arg16: i32, %arg17: i32, %arg18: i32, %arg19: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, global_kernel = "local", mix_mode = "aiv", parallel_mode = "simd"} {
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
    %7 = arith.index_cast %arg8 : i64 to index
    %8 = arith.index_cast %arg7 : i64 to index
    %9 = arith.muli %arg18, %arg11 : i32
    %10 = arith.index_cast %9 : i32 to index
    %11 = arith.muli %arg18, %arg12 : i32
    %12 = arith.index_cast %11 : i32 to index
    %13 = arith.muli %arg17, %c64_i32 : i32
    %14 = arith.index_cast %13 : i32 to index
    %reinterpret_cast = memref.reinterpret_cast %arg4 to offset: [%12], sizes: [128], strides: [1] : memref<?xbf16> to memref<128xbf16, strided<[1], offset: ?>>
    %alloc = memref.alloc() : memref<128xbf16>
    %15 = arith.index_cast %arg12 : i32 to index
    %16 = arith.maxsi %15, %c0 : index
    %17 = arith.minsi %16, %c128 : index
    %18 = arith.cmpi slt, %17, %c128 : index
    scf.if %18 {
      linalg.fill ins(%cst_0 : bf16) outs(%alloc : memref<128xbf16>)
    } {hivm.unlikely_condition}
    %subview = memref.subview %reinterpret_cast[0] [%17] [1] : memref<128xbf16, strided<[1], offset: ?>> to memref<?xbf16, strided<[1], offset: ?>>
    %subview_2 = memref.subview %alloc[0] [%17] [1] : memref<128xbf16> to memref<?xbf16, strided<[1]>>
    memref.copy %subview, %subview_2 : memref<?xbf16, strided<[1], offset: ?>> to memref<?xbf16, strided<[1]>>
    %19 = bufferization.to_tensor %alloc restrict writable : memref<128xbf16>
    %20 = arith.extf %19 : tensor<128xbf16> to tensor<128xf32>
    %21 = arith.muli %14, %8 : index
    %22 = arith.addi %21, %12 : index
    %reinterpret_cast_3 = memref.reinterpret_cast %arg2 to offset: [%22], sizes: [64, 128], strides: [%8, 1] : memref<?xbf16> to memref<64x128xbf16, strided<[?, 1], offset: ?>>
    %alloc_4 = memref.alloc() : memref<64x128xbf16>
    %23 = arith.addi %14, %c64 : index
    %24 = arith.index_cast %arg11 : i32 to index
    %25 = arith.maxsi %14, %24 : index
    %26 = arith.minsi %23, %25 : index
    %27 = arith.subi %26, %14 : index
    %28 = arith.minsi %27, %c64 : index
    %29 = arith.maxsi %28, %c0 : index
    %30 = arith.minsi %17, %c128 : index
    %31 = arith.maxsi %30, %c0 : index
    %32 = arith.cmpi slt, %29, %c64 : index
    %33 = arith.cmpi slt, %31, %c128 : index
    %34 = arith.ori %32, %33 : i1
    scf.if %34 {
      linalg.fill ins(%cst_0 : bf16) outs(%alloc_4 : memref<64x128xbf16>)
    } {hivm.unlikely_condition}
    %subview_5 = memref.subview %reinterpret_cast_3[0, 0] [%29, %31] [1, 1] : memref<64x128xbf16, strided<[?, 1], offset: ?>> to memref<?x?xbf16, strided<[?, 1], offset: ?>>
    %subview_6 = memref.subview %alloc_4[0, 0] [%29, %31] [1, 1] : memref<64x128xbf16> to memref<?x?xbf16, strided<[128, 1]>>
    memref.copy %subview_5, %subview_6 : memref<?x?xbf16, strided<[?, 1], offset: ?>> to memref<?x?xbf16, strided<[128, 1]>>
    %35 = bufferization.to_tensor %alloc_4 restrict writable : memref<64x128xbf16>
    %36 = arith.extf %35 : tensor<64x128xbf16> to tensor<64x128xf32>
    %37 = arith.minsi %29, %c64 : index
    %alloc_7 = memref.alloc() : memref<64x128xbf16>
    %c128_8 = arith.constant 128 : index
    %38 = arith.cmpi eq, %17, %c128_8 : index
    scf.if %38 {
      scf.for %arg20 = %c0 to %37 step %c1 {
        %62 = arith.index_cast %arg20 : index to i32
        %63 = arith.addi %13, %62 : i32
        %64 = arith.divsi %63, %c32_i32 : i32
        %65 = arith.extsi %64 : i32 to i64
        %66 = arith.muli %65, %arg10 : i64
        %67 = arith.remsi %63, %c32_i32 : i32
        %68 = arith.extsi %67 : i32 to i64
        %69 = arith.muli %68, %arg9 : i64
        %70 = arith.addi %66, %69 : i64
        %71 = arith.index_cast %70 : i64 to index
        %72 = arith.addi %71, %12 : index
        %reinterpret_cast_18 = memref.reinterpret_cast %arg5 to offset: [%72], sizes: [1, 128], strides: [128, 1] : memref<?xbf16> to memref<1x128xbf16, strided<[128, 1], offset: ?>>
        %subview_19 = memref.subview %alloc_7[%arg20, 0] [1, 128] [1, 1] : memref<64x128xbf16> to memref<1x128xbf16, strided<[128, 1], offset: ?>>
        %subview_20 = memref.subview %reinterpret_cast_18[0, 0] [1, %17] [1, 1] : memref<1x128xbf16, strided<[128, 1], offset: ?>> to memref<1x?xbf16, strided<[128, 1], offset: ?>>
        %subview_21 = memref.subview %subview_19[0, 0] [1, %17] [1, 1] : memref<1x128xbf16, strided<[128, 1], offset: ?>> to memref<1x?xbf16, strided<[128, 1], offset: ?>>
        memref.copy %reinterpret_cast_18, %subview_19 : memref<1x128xbf16, strided<[128, 1], offset: ?>> to memref<1x128xbf16, strided<[128, 1], offset: ?>>
      } {ExtractedLoadOrStore, hivm.parallel_loop}
    } else {
      scf.for %arg20 = %c0 to %37 step %c1 {
        %62 = arith.index_cast %arg20 : index to i32
        %63 = arith.addi %13, %62 : i32
        %64 = arith.divsi %63, %c32_i32 : i32
        %65 = arith.extsi %64 : i32 to i64
        %66 = arith.muli %65, %arg10 : i64
        %67 = arith.remsi %63, %c32_i32 : i32
        %68 = arith.extsi %67 : i32 to i64
        %69 = arith.muli %68, %arg9 : i64
        %70 = arith.addi %66, %69 : i64
        %71 = arith.index_cast %70 : i64 to index
        %72 = arith.addi %71, %12 : index
        %reinterpret_cast_18 = memref.reinterpret_cast %arg5 to offset: [%72], sizes: [1, 128], strides: [128, 1] : memref<?xbf16> to memref<1x128xbf16, strided<[128, 1], offset: ?>>
        %subview_19 = memref.subview %alloc_7[%arg20, 0] [1, 128] [1, 1] : memref<64x128xbf16> to memref<1x128xbf16, strided<[128, 1], offset: ?>>
        %subview_20 = memref.subview %reinterpret_cast_18[0, 0] [1, %17] [1, 1] : memref<1x128xbf16, strided<[128, 1], offset: ?>> to memref<1x?xbf16, strided<[128, 1], offset: ?>>
        %subview_21 = memref.subview %subview_19[0, 0] [1, %17] [1, 1] : memref<1x128xbf16, strided<[128, 1], offset: ?>> to memref<1x?xbf16, strided<[128, 1], offset: ?>>
        memref.copy %subview_20, %subview_21 : memref<1x?xbf16, strided<[128, 1], offset: ?>> to memref<1x?xbf16, strided<[128, 1], offset: ?>>
      } {ExtractedLoadOrStore, hivm.parallel_loop}
    }
    %39 = bufferization.to_tensor %alloc_7 restrict writable : memref<64x128xbf16>
    %extracted_slice = tensor.extract_slice %39[0, 0] [%29, %31] [1, 1] : tensor<64x128xbf16> to tensor<?x?xbf16>
    %inserted_slice = tensor.insert_slice %extracted_slice into %5[0, 0] [%29, %31] [1, 1] : tensor<?x?xbf16> into tensor<64x128xbf16>
    %40 = arith.extf %inserted_slice : tensor<64x128xbf16> to tensor<64x128xf32>
    %extracted_slice_9 = tensor.extract_slice %36[0, 0] [64, %17] [1, 1] : tensor<64x128xf32> to tensor<64x?xf32>
    %inserted_slice_10 = tensor.insert_slice %extracted_slice_9 into %1[0, 0] [64, %17] [1, 1] : tensor<64x?xf32> into tensor<64x128xf32>
    %41 = arith.mulf %inserted_slice_10, %inserted_slice_10 : tensor<64x128xf32>
    %42 = linalg.fill ins(%cst_1 : f32) outs(%2 : tensor<64xf32>) -> tensor<64xf32>
    %reduced = linalg.reduce ins(%41 : tensor<64x128xf32>) outs(%42 : tensor<64xf32>) dimensions = [1]
      (%in: f32, %init: f32) {
        %62 = arith.addf %in, %init : f32
        linalg.yield %62 : f32
      }
    %43 = arith.sitofp %arg12 : i32 to f32
    %44 = linalg.fill ins(%43 : f32) outs(%2 : tensor<64xf32>) -> tensor<64xf32>
    %45 = arith.divf %reduced, %44 : tensor<64xf32>
    %46 = linalg.fill ins(%arg13 : f32) outs(%2 : tensor<64xf32>) -> tensor<64xf32>
    %47 = arith.addf %45, %46 : tensor<64xf32>
    %48 = math.sqrt %47 : tensor<64xf32>
    %49 = arith.divf %3, %48 : tensor<64xf32>
    %50 = arith.addi %10, %14 : index
    %reinterpret_cast_11 = memref.reinterpret_cast %arg6 to offset: [%50], sizes: [64], strides: [1] : memref<?xf32> to memref<64xf32, strided<[1], offset: ?>>
    %extracted_slice_12 = tensor.extract_slice %49[0] [%27] [1] : tensor<64xf32> to tensor<?xf32>
    %subview_13 = memref.subview %reinterpret_cast_11[0] [%27] [1] : memref<64xf32, strided<[1], offset: ?>> to memref<?xf32, strided<[1], offset: ?>>
    bufferization.materialize_in_destination %extracted_slice_12 in writable %subview_13 : (tensor<?xf32>, memref<?xf32, strided<[1], offset: ?>>) -> ()
    %broadcasted = linalg.broadcast ins(%49 : tensor<64xf32>) outs(%0 : tensor<64x128xf32>) dimensions = [1]
    %51 = arith.mulf %36, %broadcasted : tensor<64x128xf32>
    %broadcasted_14 = linalg.broadcast ins(%20 : tensor<128xf32>) outs(%0 : tensor<64x128xf32>) dimensions = [0]
    %52 = arith.mulf %51, %broadcasted_14 : tensor<64x128xf32>
    %53 = arith.subf %1, %40 : tensor<64x128xf32>
    %54 = math.exp %53 : tensor<64x128xf32>
    %55 = arith.addf %54, %6 : tensor<64x128xf32>
    %56 = arith.divf %6, %55 : tensor<64x128xf32>
    %57 = arith.mulf %40, %56 : tensor<64x128xf32>
    %58 = arith.mulf %52, %57 : tensor<64x128xf32>
    %59 = arith.muli %14, %7 : index
    %60 = arith.addi %59, %12 : index
    %reinterpret_cast_15 = memref.reinterpret_cast %arg3 to offset: [%60], sizes: [64, 128], strides: [%7, 1] : memref<?xbf16> to memref<64x128xbf16, strided<[?, 1], offset: ?>>
    %61 = arith.truncf %58 : tensor<64x128xf32> to tensor<64x128xbf16>
    %extracted_slice_16 = tensor.extract_slice %61[0, 0] [%29, %31] [1, 1] : tensor<64x128xbf16> to tensor<?x?xbf16>
    %subview_17 = memref.subview %reinterpret_cast_15[0, 0] [%29, %31] [1, 1] : memref<64x128xbf16, strided<[?, 1], offset: ?>> to memref<?x?xbf16, strided<[?, 1], offset: ?>>
    bufferization.materialize_in_destination %extracted_slice_16 in writable %subview_17 : (tensor<?x?xbf16>, memref<?x?xbf16, strided<[?, 1], offset: ?>>) -> ()
    return
  }
}
