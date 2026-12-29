module attributes {hacc.target = #hacc.target<"Ascend910B2">} {
  func.func @fused_recurrent_gated_delta_rule_fwd_kernel(%arg0: memref<?xi8>, %arg1: memref<?xi8>, %arg2: memref<?xbf16> {tt.tensor_kind = 0 : i32}, %arg3: memref<?xbf16> {tt.tensor_kind = 0 : i32}, %arg4: memref<?xbf16> {tt.tensor_kind = 0 : i32}, %arg5: memref<?xf32> {tt.tensor_kind = 0 : i32}, %arg6: memref<?xbf16> {tt.tensor_kind = 0 : i32}, %arg7: memref<?xbf16> {tt.tensor_kind = 1 : i32}, %arg8: memref<?xf32> {tt.tensor_kind = 0 : i32}, %arg9: memref<?xf32> {tt.tensor_kind = 1 : i32}, %arg10: f32, %arg11: i64, %arg12: i64, %arg13: i32, %arg14: i32, %arg15: i32, %arg16: i32, %arg17: i32, %arg18: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, global_kernel = "local", mix_mode = "aiv", parallel_mode = "simd"} {
    %c0 = arith.constant 0 : index
    %cst = arith.constant 9.99999997E-7 : f32
    %c1_i64 = arith.constant 1 : i64
    %cst_0 = arith.constant 0.000000e+00 : bf16
    %cst_1 = arith.constant 0.000000e+00 : f32
    %c128 = arith.constant 128 : index
    %c32 = arith.constant 32 : index
    %c32_i32 = arith.constant 32 : i32
    %c2_i32 = arith.constant 2 : i32
    %c128_i64 = arith.constant 128 : i64
    %c32_i64 = arith.constant 32 : i64
    %c128_i32 = arith.constant 128 : i32
    %c4096_i32 = arith.constant 4096 : i32
    %c0_i64 = arith.constant 0 : i64
    %c524288_i64 = arith.constant 524288 : i64
    %c16384_i32 = arith.constant 16384 : i32
    %0 = tensor.empty() : tensor<32x128xf32>
    %1 = linalg.fill ins(%cst_1 : f32) outs(%0 : tensor<32x128xf32>) -> tensor<32x128xf32>
    %2 = tensor.empty() : tensor<1xf32>
    %3 = linalg.fill ins(%cst : f32) outs(%2 : tensor<1xf32>) -> tensor<1xf32>
    %4 = arith.divsi %arg18, %c32_i32 : i32
    %5 = arith.remsi %arg18, %c32_i32 : i32
    %6 = arith.divsi %5, %c2_i32 : i32
    %7 = arith.extsi %4 : i32 to i64
    %8 = arith.muli %7, %arg12 : i64
    %9 = arith.cmpi eq, %arg12, %c0_i64 : i64
    scf.if %9 {
    } else {
      %10 = arith.muli %arg16, %c128_i32 : i32
      %11 = arith.muli %arg17, %c32_i32 : i32
      %12 = arith.extsi %6 : i32 to i64
      %13 = arith.muli %12, %arg12 : i64
      %14 = arith.muli %13, %c128_i64 : i64
      %15 = arith.index_cast %14 : i64 to index
      %16 = arith.extsi %5 : i32 to i64
      %17 = arith.muli %16, %arg12 : i64
      %18 = arith.muli %17, %c128_i64 : i64
      %19 = arith.index_cast %18 : i64 to index
      %20 = arith.muli %8, %c32_i64 : i64
      %21 = arith.index_cast %20 : i64 to index
      %22 = arith.index_cast %5 : i32 to index
      %23 = arith.addi %21, %22 : index
      %24 = arith.extsi %arg16 : i32 to i64
      %25 = arith.muli %24, %arg12 : i64
      %26 = arith.addi %25, %8 : i64
      %27 = arith.muli %26, %c32_i64 : i64
      %28 = arith.addi %27, %16 : i64
      %29 = arith.muli %28, %c128_i64 : i64
      %30 = arith.index_cast %29 : i64 to index
      %31 = arith.muli %8, %c524288_i64 : i64
      %32 = arith.index_cast %31 : i64 to index
      %33 = arith.muli %5, %c16384_i32 : i32
      %34 = arith.index_cast %33 : i32 to index
      %35 = arith.addi %32, %34 : index
      %36 = arith.muli %arg17, %c4096_i32 : i32
      %37 = arith.addi %36, %10 : i32
      %38 = arith.index_cast %37 : i32 to index
      %39 = arith.addi %35, %38 : index
      %reinterpret_cast = memref.reinterpret_cast %arg8 to offset: [%39], sizes: [32, 128], strides: [128, 1] : memref<?xf32> to memref<32x128xf32, strided<[128, 1], offset: ?>>
      %alloc = memref.alloc() : memref<32x128xf32>
      %40 = arith.index_cast %11 : i32 to index
      %41 = arith.addi %40, %c32 : index
      %42 = arith.maxsi %40, %c128 : index
      %43 = arith.minsi %41, %42 : index
      %44 = arith.subi %43, %40 : index
      %45 = arith.index_cast %10 : i32 to index
      %46 = arith.addi %45, %c128 : index
      %47 = arith.maxsi %45, %c128 : index
      %48 = arith.minsi %46, %47 : index
      %49 = arith.subi %48, %45 : index
      %50 = arith.minsi %44, %c32 : index
      %51 = arith.maxsi %50, %c0 : index
      %52 = arith.minsi %49, %c128 : index
      %53 = arith.maxsi %52, %c0 : index
      %54 = arith.cmpi slt, %51, %c32 : index
      %55 = arith.cmpi slt, %53, %c128 : index
      %56 = arith.ori %54, %55 : i1
      scf.if %56 {
        linalg.fill ins(%cst_1 : f32) outs(%alloc : memref<32x128xf32>)
      } {hivm.unlikely_condition}
      %subview = memref.subview %reinterpret_cast[0, 0] [%51, %53] [1, 1] : memref<32x128xf32, strided<[128, 1], offset: ?>> to memref<?x?xf32, strided<[128, 1], offset: ?>>
      %subview_2 = memref.subview %alloc[0, 0] [%51, %53] [1, 1] : memref<32x128xf32> to memref<?x?xf32, strided<[128, 1]>>
      memref.copy %subview, %subview_2 : memref<?x?xf32, strided<[128, 1], offset: ?>> to memref<?x?xf32, strided<[128, 1]>>
      %57 = bufferization.to_tensor %alloc restrict writable : memref<32x128xf32>
      %58 = arith.addf %57, %1 : tensor<32x128xf32>
      %59 = tensor.empty() : tensor<128xf32>
      %60 = linalg.fill ins(%arg10 : f32) outs(%59 : tensor<128xf32>) -> tensor<128xf32>
      %61 = arith.index_cast %23 : index to i64
      %62:7 = scf.for %arg19 = %c0_i64 to %arg12 step %c1_i64 iter_args(%arg20 = %10, %arg21 = %10, %arg22 = %11, %arg23 = %61, %arg24 = %61, %arg25 = %11, %arg26 = %58) -> (i32, i32, i32, i64, i64, i32, tensor<32x128xf32>)  : i64 {
        %64 = arith.index_cast %arg25 : i32 to index
        %65 = arith.index_cast %arg22 : i32 to index
        %66 = arith.index_cast %arg21 : i32 to index
        %67 = arith.index_cast %arg20 : i32 to index
        %68 = arith.index_cast %arg24 : i64 to index
        %69 = arith.index_cast %arg23 : i64 to index
        %70 = arith.addi %15, %67 : index
        %reinterpret_cast_5 = memref.reinterpret_cast %arg2 to offset: [%70], sizes: [128], strides: [1] : memref<?xbf16> to memref<128xbf16, strided<[1], offset: ?>>
        %71 = arith.addi %15, %66 : index
        %reinterpret_cast_6 = memref.reinterpret_cast %arg3 to offset: [%71], sizes: [128], strides: [1] : memref<?xbf16> to memref<128xbf16, strided<[1], offset: ?>>
        %72 = arith.addi %19, %65 : index
        %reinterpret_cast_7 = memref.reinterpret_cast %arg4 to offset: [%72], sizes: [32], strides: [1] : memref<?xbf16> to memref<32xbf16, strided<[1], offset: ?>>
        %73 = arith.addi %30, %64 : index
        %reinterpret_cast_8 = memref.reinterpret_cast %arg7 to offset: [%73], sizes: [32], strides: [1] : memref<?xbf16> to memref<32xbf16, strided<[1], offset: ?>>
        %alloc_9 = memref.alloc() : memref<128xbf16>
        %74 = arith.cmpi slt, %49, %c128 : index
        scf.if %74 {
          linalg.fill ins(%cst_0 : bf16) outs(%alloc_9 : memref<128xbf16>)
        } {hivm.unlikely_condition}
        %subview_10 = memref.subview %reinterpret_cast_5[0] [%49] [1] : memref<128xbf16, strided<[1], offset: ?>> to memref<?xbf16, strided<[1], offset: ?>>
        %subview_11 = memref.subview %alloc_9[0] [%49] [1] : memref<128xbf16> to memref<?xbf16, strided<[1]>>
        memref.copy %subview_10, %subview_11 : memref<?xbf16, strided<[1], offset: ?>> to memref<?xbf16, strided<[1]>>
        %75 = bufferization.to_tensor %alloc_9 restrict writable : memref<128xbf16>
        %76 = arith.extf %75 : tensor<128xbf16> to tensor<128xf32>
        %alloc_12 = memref.alloc() : memref<128xbf16>
        scf.if %74 {
          linalg.fill ins(%cst_0 : bf16) outs(%alloc_12 : memref<128xbf16>)
        } {hivm.unlikely_condition}
        %subview_13 = memref.subview %reinterpret_cast_6[0] [%49] [1] : memref<128xbf16, strided<[1], offset: ?>> to memref<?xbf16, strided<[1], offset: ?>>
        %subview_14 = memref.subview %alloc_12[0] [%49] [1] : memref<128xbf16> to memref<?xbf16, strided<[1]>>
        memref.copy %subview_13, %subview_14 : memref<?xbf16, strided<[1], offset: ?>> to memref<?xbf16, strided<[1]>>
        %77 = bufferization.to_tensor %alloc_12 restrict writable : memref<128xbf16>
        %78 = arith.extf %77 : tensor<128xbf16> to tensor<128xf32>
        %alloc_15 = memref.alloc() : memref<32xbf16>
        %79 = arith.cmpi slt, %44, %c32 : index
        scf.if %79 {
          linalg.fill ins(%cst_0 : bf16) outs(%alloc_15 : memref<32xbf16>)
        } {hivm.unlikely_condition}
        %subview_16 = memref.subview %reinterpret_cast_7[0] [%44] [1] : memref<32xbf16, strided<[1], offset: ?>> to memref<?xbf16, strided<[1], offset: ?>>
        %subview_17 = memref.subview %alloc_15[0] [%44] [1] : memref<32xbf16> to memref<?xbf16, strided<[1]>>
        memref.copy %subview_16, %subview_17 : memref<?xbf16, strided<[1], offset: ?>> to memref<?xbf16, strided<[1]>>
        %80 = bufferization.to_tensor %alloc_15 restrict writable : memref<32xbf16>
        %81 = arith.extf %80 : tensor<32xbf16> to tensor<32xf32>
        %82 = arith.mulf %76, %76 : tensor<128xf32>
        %83 = bufferization.alloc_tensor() : tensor<f32>
        %84 = linalg.fill ins(%cst_1 : f32) outs(%83 : tensor<f32>) -> tensor<f32>
        %reduced = linalg.reduce ins(%82 : tensor<128xf32>) outs(%84 : tensor<f32>) dimensions = [0]
          (%in: f32, %init: f32) {
            %119 = arith.addf %in, %init : f32
            linalg.yield %119 : f32
          }
        %extracted = tensor.extract %reduced[] : tensor<f32>
        %inserted = tensor.insert %extracted into %2[%c0] : tensor<1xf32>
        %85 = arith.addf %inserted, %3 : tensor<1xf32>
        %extracted_18 = tensor.extract %85[%c0] : tensor<1xf32>
        %inserted_19 = tensor.insert %extracted_18 into %2[%c0] : tensor<1xf32>
        %86 = math.sqrt %inserted_19 : tensor<1xf32>
        %extracted_20 = tensor.extract %86[%c0] : tensor<1xf32>
        %87 = linalg.fill ins(%extracted_20 : f32) outs(%59 : tensor<128xf32>) -> tensor<128xf32>
        %88 = arith.divf %76, %87 : tensor<128xf32>
        %89 = arith.mulf %78, %78 : tensor<128xf32>
        %90 = bufferization.alloc_tensor() : tensor<f32>
        %91 = linalg.fill ins(%cst_1 : f32) outs(%90 : tensor<f32>) -> tensor<f32>
        %reduced_21 = linalg.reduce ins(%89 : tensor<128xf32>) outs(%91 : tensor<f32>) dimensions = [0]
          (%in: f32, %init: f32) {
            %119 = arith.addf %in, %init : f32
            linalg.yield %119 : f32
          }
        %extracted_22 = tensor.extract %reduced_21[] : tensor<f32>
        %inserted_23 = tensor.insert %extracted_22 into %2[%c0] : tensor<1xf32>
        %92 = arith.addf %inserted_23, %3 : tensor<1xf32>
        %extracted_24 = tensor.extract %92[%c0] : tensor<1xf32>
        %inserted_25 = tensor.insert %extracted_24 into %2[%c0] : tensor<1xf32>
        %93 = math.sqrt %inserted_25 : tensor<1xf32>
        %extracted_26 = tensor.extract %93[%c0] : tensor<1xf32>
        %94 = linalg.fill ins(%extracted_26 : f32) outs(%59 : tensor<128xf32>) -> tensor<128xf32>
        %95 = arith.divf %78, %94 : tensor<128xf32>
        %96 = arith.mulf %88, %60 : tensor<128xf32>
        %reinterpret_cast_27 = memref.reinterpret_cast %arg5 to offset: [%68], sizes: [1], strides: [1] : memref<?xf32> to memref<1xf32, strided<[1], offset: ?>>
        %97 = memref.load %reinterpret_cast_27[%c0] : memref<1xf32, strided<[1], offset: ?>>
        %inserted_28 = tensor.insert %97 into %2[%c0] : tensor<1xf32>
        %98 = math.exp %inserted_28 : tensor<1xf32>
        %extracted_29 = tensor.extract %98[%c0] : tensor<1xf32>
        %99 = linalg.fill ins(%extracted_29 : f32) outs(%0 : tensor<32x128xf32>) -> tensor<32x128xf32>
        %100 = arith.mulf %arg26, %99 : tensor<32x128xf32>
        %broadcasted = linalg.broadcast ins(%95 : tensor<128xf32>) outs(%0 : tensor<32x128xf32>) dimensions = [0]
        %101 = arith.mulf %100, %broadcasted : tensor<32x128xf32>
        %102 = tensor.empty() : tensor<32xf32>
        %103 = linalg.fill ins(%cst_1 : f32) outs(%102 : tensor<32xf32>) -> tensor<32xf32>
        %reduced_30 = linalg.reduce ins(%101 : tensor<32x128xf32>) outs(%103 : tensor<32xf32>) dimensions = [1]
          (%in: f32, %init: f32) {
            %119 = arith.addf %in, %init : f32
            linalg.yield %119 : f32
          }
        %104 = arith.subf %81, %reduced_30 : tensor<32xf32>
        %reinterpret_cast_31 = memref.reinterpret_cast %arg6 to offset: [%69], sizes: [1], strides: [1] : memref<?xbf16> to memref<1xbf16, strided<[1], offset: ?>>
        %105 = memref.load %reinterpret_cast_31[%c0] : memref<1xbf16, strided<[1], offset: ?>>
        %106 = arith.extf %105 : bf16 to f32
        %107 = linalg.fill ins(%106 : f32) outs(%102 : tensor<32xf32>) -> tensor<32xf32>
        %108 = arith.mulf %104, %107 : tensor<32xf32>
        %broadcasted_32 = linalg.broadcast ins(%108 : tensor<32xf32>) outs(%0 : tensor<32x128xf32>) dimensions = [1]
        %109 = arith.mulf %broadcasted_32, %broadcasted : tensor<32x128xf32>
        %110 = arith.addf %100, %109 : tensor<32x128xf32>
        %broadcasted_33 = linalg.broadcast ins(%96 : tensor<128xf32>) outs(%0 : tensor<32x128xf32>) dimensions = [0]
        %111 = arith.mulf %110, %broadcasted_33 : tensor<32x128xf32>
        %reduced_34 = linalg.reduce ins(%111 : tensor<32x128xf32>) outs(%103 : tensor<32xf32>) dimensions = [1]
          (%in: f32, %init: f32) {
            %119 = arith.addf %in, %init : f32
            linalg.yield %119 : f32
          }
        %112 = arith.truncf %reduced_34 : tensor<32xf32> to tensor<32xbf16>
        %extracted_slice_35 = tensor.extract_slice %112[0] [%44] [1] : tensor<32xbf16> to tensor<?xbf16>
        %subview_36 = memref.subview %reinterpret_cast_8[0] [%44] [1] : memref<32xbf16, strided<[1], offset: ?>> to memref<?xbf16, strided<[1], offset: ?>>
        bufferization.materialize_in_destination %extracted_slice_35 in writable %subview_36 : (tensor<?xbf16>, memref<?xbf16, strided<[1], offset: ?>>) -> ()
        %113 = arith.addi %arg20, %c128_i32 : i32
        %114 = arith.addi %arg21, %c128_i32 : i32
        %115 = arith.addi %arg25, %c4096_i32 : i32
        %116 = arith.addi %arg22, %c128_i32 : i32
        %117 = arith.addi %arg23, %c32_i64 : i64
        %118 = arith.addi %arg24, %c32_i64 : i64
        scf.yield %113, %114, %116, %117, %118, %115, %110 : i32, i32, i32, i64, i64, i32, tensor<32x128xf32>
      }
      %63 = arith.addi %34, %38 : index
      %reinterpret_cast_3 = memref.reinterpret_cast %arg9 to offset: [%63], sizes: [32, 128], strides: [128, 1] : memref<?xf32> to memref<32x128xf32, strided<[128, 1], offset: ?>>
      %extracted_slice = tensor.extract_slice %62#6[0, 0] [%51, %53] [1, 1] : tensor<32x128xf32> to tensor<?x?xf32>
      %subview_4 = memref.subview %reinterpret_cast_3[0, 0] [%51, %53] [1, 1] : memref<32x128xf32, strided<[128, 1], offset: ?>> to memref<?x?xf32, strided<[128, 1], offset: ?>>
      bufferization.materialize_in_destination %extracted_slice in writable %subview_4 : (tensor<?x?xf32>, memref<?x?xf32, strided<[128, 1], offset: ?>>) -> ()
    }
    return
  }
}
