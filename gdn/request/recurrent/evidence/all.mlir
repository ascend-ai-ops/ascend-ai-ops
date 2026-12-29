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
    %c128_i32 = arith.constant 128 : i32
    %c32_i64 = arith.constant 32 : i64
    %c128_i64 = arith.constant 128 : i64
    %c524288_i64 = arith.constant 524288 : i64
    %c4096_i32 = arith.constant 4096 : i32
    %c0_i64 = arith.constant 0 : i64
    %c16384_i32 = arith.constant 16384 : i32
    %0 = tensor.empty() : tensor<32x128xf32>
    %1 = linalg.fill ins(%cst_1 : f32) outs(%0 : tensor<32x128xf32>) -> tensor<32x128xf32>
    %2 = tensor.empty() : tensor<1xf32>
    %3 = linalg.fill ins(%cst : f32) outs(%2 : tensor<1xf32>) -> tensor<1xf32>
    %4 = arith.divsi %arg18, %c32_i32 : i32
    %5 = arith.remsi %arg18, %c32_i32 : i32
    %6 = arith.extsi %4 : i32 to i64
    %7 = arith.muli %6, %arg12 : i64
    %8 = arith.cmpi eq, %arg12, %c0_i64 : i64
    scf.if %8 {
    } else {
      %9 = arith.muli %arg16, %c128_i32 : i32
      %10 = arith.muli %arg17, %c32_i32 : i32
      %11 = arith.muli %7, %c32_i64 : i64
      %12 = arith.extsi %5 : i32 to i64
      %13 = arith.addi %11, %12 : i64
      %14 = arith.muli %13, %c128_i64 : i64
      %15 = arith.index_cast %14 : i64 to index
      %16 = arith.index_cast %11 : i64 to index
      %17 = arith.index_cast %5 : i32 to index
      %18 = arith.addi %16, %17 : index
      %19 = arith.extsi %arg16 : i32 to i64
      %20 = arith.muli %19, %arg12 : i64
      %21 = arith.addi %20, %7 : i64
      %22 = arith.muli %21, %c32_i64 : i64
      %23 = arith.addi %22, %12 : i64
      %24 = arith.muli %23, %c128_i64 : i64
      %25 = arith.index_cast %24 : i64 to index
      %26 = arith.muli %7, %c524288_i64 : i64
      %27 = arith.index_cast %26 : i64 to index
      %28 = arith.muli %5, %c16384_i32 : i32
      %29 = arith.index_cast %28 : i32 to index
      %30 = arith.addi %27, %29 : index
      %31 = arith.muli %arg17, %c4096_i32 : i32
      %32 = arith.addi %31, %9 : i32
      %33 = arith.index_cast %32 : i32 to index
      %34 = arith.addi %30, %33 : index
      %reinterpret_cast = memref.reinterpret_cast %arg8 to offset: [%34], sizes: [32, 128], strides: [128, 1] : memref<?xf32> to memref<32x128xf32, strided<[128, 1], offset: ?>>
      %alloc = memref.alloc() : memref<32x128xf32>
      %35 = arith.index_cast %10 : i32 to index
      %36 = arith.addi %35, %c32 : index
      %37 = arith.maxsi %35, %c128 : index
      %38 = arith.minsi %36, %37 : index
      %39 = arith.subi %38, %35 : index
      %40 = arith.index_cast %9 : i32 to index
      %41 = arith.addi %40, %c128 : index
      %42 = arith.maxsi %40, %c128 : index
      %43 = arith.minsi %41, %42 : index
      %44 = arith.subi %43, %40 : index
      %45 = arith.minsi %39, %c32 : index
      %46 = arith.maxsi %45, %c0 : index
      %47 = arith.minsi %44, %c128 : index
      %48 = arith.maxsi %47, %c0 : index
      %49 = arith.cmpi slt, %46, %c32 : index
      %50 = arith.cmpi slt, %48, %c128 : index
      %51 = arith.ori %49, %50 : i1
      scf.if %51 {
        linalg.fill ins(%cst_1 : f32) outs(%alloc : memref<32x128xf32>)
      } {hivm.unlikely_condition}
      %subview = memref.subview %reinterpret_cast[0, 0] [%46, %48] [1, 1] : memref<32x128xf32, strided<[128, 1], offset: ?>> to memref<?x?xf32, strided<[128, 1], offset: ?>>
      %subview_2 = memref.subview %alloc[0, 0] [%46, %48] [1, 1] : memref<32x128xf32> to memref<?x?xf32, strided<[128, 1]>>
      memref.copy %subview, %subview_2 : memref<?x?xf32, strided<[128, 1], offset: ?>> to memref<?x?xf32, strided<[128, 1]>>
      %52 = bufferization.to_tensor %alloc restrict writable : memref<32x128xf32>
      %53 = arith.addf %52, %1 : tensor<32x128xf32>
      %54 = tensor.empty() : tensor<128xf32>
      %55 = linalg.fill ins(%arg10 : f32) outs(%54 : tensor<128xf32>) -> tensor<128xf32>
      %56 = arith.index_cast %18 : index to i64
      %57:7 = scf.for %arg19 = %c0_i64 to %arg12 step %c1_i64 iter_args(%arg20 = %9, %arg21 = %9, %arg22 = %10, %arg23 = %56, %arg24 = %56, %arg25 = %10, %arg26 = %53) -> (i32, i32, i32, i64, i64, i32, tensor<32x128xf32>)  : i64 {
        %58 = arith.index_cast %arg25 : i32 to index
        %59 = arith.index_cast %arg22 : i32 to index
        %60 = arith.index_cast %arg21 : i32 to index
        %61 = arith.index_cast %arg20 : i32 to index
        %62 = arith.index_cast %arg24 : i64 to index
        %63 = arith.index_cast %arg23 : i64 to index
        %64 = arith.addi %15, %61 : index
        %reinterpret_cast_3 = memref.reinterpret_cast %arg2 to offset: [%64], sizes: [128], strides: [1] : memref<?xbf16> to memref<128xbf16, strided<[1], offset: ?>>
        %65 = arith.addi %15, %60 : index
        %reinterpret_cast_4 = memref.reinterpret_cast %arg3 to offset: [%65], sizes: [128], strides: [1] : memref<?xbf16> to memref<128xbf16, strided<[1], offset: ?>>
        %66 = arith.addi %15, %59 : index
        %reinterpret_cast_5 = memref.reinterpret_cast %arg4 to offset: [%66], sizes: [32], strides: [1] : memref<?xbf16> to memref<32xbf16, strided<[1], offset: ?>>
        %67 = arith.addi %25, %58 : index
        %reinterpret_cast_6 = memref.reinterpret_cast %arg7 to offset: [%67], sizes: [32], strides: [1] : memref<?xbf16> to memref<32xbf16, strided<[1], offset: ?>>
        %alloc_7 = memref.alloc() : memref<128xbf16>
        %68 = arith.cmpi slt, %44, %c128 : index
        scf.if %68 {
          linalg.fill ins(%cst_0 : bf16) outs(%alloc_7 : memref<128xbf16>)
        } {hivm.unlikely_condition}
        %subview_8 = memref.subview %reinterpret_cast_3[0] [%44] [1] : memref<128xbf16, strided<[1], offset: ?>> to memref<?xbf16, strided<[1], offset: ?>>
        %subview_9 = memref.subview %alloc_7[0] [%44] [1] : memref<128xbf16> to memref<?xbf16, strided<[1]>>
        memref.copy %subview_8, %subview_9 : memref<?xbf16, strided<[1], offset: ?>> to memref<?xbf16, strided<[1]>>
        %69 = bufferization.to_tensor %alloc_7 restrict writable : memref<128xbf16>
        %70 = arith.extf %69 : tensor<128xbf16> to tensor<128xf32>
        %alloc_10 = memref.alloc() : memref<128xbf16>
        scf.if %68 {
          linalg.fill ins(%cst_0 : bf16) outs(%alloc_10 : memref<128xbf16>)
        } {hivm.unlikely_condition}
        %subview_11 = memref.subview %reinterpret_cast_4[0] [%44] [1] : memref<128xbf16, strided<[1], offset: ?>> to memref<?xbf16, strided<[1], offset: ?>>
        %subview_12 = memref.subview %alloc_10[0] [%44] [1] : memref<128xbf16> to memref<?xbf16, strided<[1]>>
        memref.copy %subview_11, %subview_12 : memref<?xbf16, strided<[1], offset: ?>> to memref<?xbf16, strided<[1]>>
        %71 = bufferization.to_tensor %alloc_10 restrict writable : memref<128xbf16>
        %72 = arith.extf %71 : tensor<128xbf16> to tensor<128xf32>
        %alloc_13 = memref.alloc() : memref<32xbf16>
        %73 = arith.cmpi slt, %39, %c32 : index
        scf.if %73 {
          linalg.fill ins(%cst_0 : bf16) outs(%alloc_13 : memref<32xbf16>)
        } {hivm.unlikely_condition}
        %subview_14 = memref.subview %reinterpret_cast_5[0] [%39] [1] : memref<32xbf16, strided<[1], offset: ?>> to memref<?xbf16, strided<[1], offset: ?>>
        %subview_15 = memref.subview %alloc_13[0] [%39] [1] : memref<32xbf16> to memref<?xbf16, strided<[1]>>
        memref.copy %subview_14, %subview_15 : memref<?xbf16, strided<[1], offset: ?>> to memref<?xbf16, strided<[1]>>
        %74 = bufferization.to_tensor %alloc_13 restrict writable : memref<32xbf16>
        %75 = arith.extf %74 : tensor<32xbf16> to tensor<32xf32>
        %76 = arith.mulf %70, %70 : tensor<128xf32>
        %77 = bufferization.alloc_tensor() : tensor<f32>
        %78 = linalg.fill ins(%cst_1 : f32) outs(%77 : tensor<f32>) -> tensor<f32>
        %reduced = linalg.reduce ins(%76 : tensor<128xf32>) outs(%78 : tensor<f32>) dimensions = [0]
          (%in: f32, %init: f32) {
            %118 = arith.addf %in, %init : f32
            linalg.yield %118 : f32
          }
        %extracted = tensor.extract %reduced[] : tensor<f32>
        %inserted = tensor.insert %extracted into %2[%c0] : tensor<1xf32>
        %79 = arith.addf %inserted, %3 : tensor<1xf32>
        %extracted_16 = tensor.extract %79[%c0] : tensor<1xf32>
        %inserted_17 = tensor.insert %extracted_16 into %2[%c0] : tensor<1xf32>
        %80 = math.sqrt %inserted_17 : tensor<1xf32>
        %extracted_18 = tensor.extract %80[%c0] : tensor<1xf32>
        %81 = linalg.fill ins(%extracted_18 : f32) outs(%54 : tensor<128xf32>) -> tensor<128xf32>
        %82 = arith.divf %70, %81 : tensor<128xf32>
        %83 = arith.mulf %72, %72 : tensor<128xf32>
        %84 = bufferization.alloc_tensor() : tensor<f32>
        %85 = linalg.fill ins(%cst_1 : f32) outs(%84 : tensor<f32>) -> tensor<f32>
        %reduced_19 = linalg.reduce ins(%83 : tensor<128xf32>) outs(%85 : tensor<f32>) dimensions = [0]
          (%in: f32, %init: f32) {
            %118 = arith.addf %in, %init : f32
            linalg.yield %118 : f32
          }
        %extracted_20 = tensor.extract %reduced_19[] : tensor<f32>
        %inserted_21 = tensor.insert %extracted_20 into %2[%c0] : tensor<1xf32>
        %86 = arith.addf %inserted_21, %3 : tensor<1xf32>
        %extracted_22 = tensor.extract %86[%c0] : tensor<1xf32>
        %inserted_23 = tensor.insert %extracted_22 into %2[%c0] : tensor<1xf32>
        %87 = math.sqrt %inserted_23 : tensor<1xf32>
        %extracted_24 = tensor.extract %87[%c0] : tensor<1xf32>
        %88 = linalg.fill ins(%extracted_24 : f32) outs(%54 : tensor<128xf32>) -> tensor<128xf32>
        %89 = arith.divf %72, %88 : tensor<128xf32>
        %90 = arith.mulf %82, %55 : tensor<128xf32>
        %reinterpret_cast_25 = memref.reinterpret_cast %arg5 to offset: [%62], sizes: [1], strides: [1] : memref<?xf32> to memref<1xf32, strided<[1], offset: ?>>
        %91 = memref.load %reinterpret_cast_25[%c0] : memref<1xf32, strided<[1], offset: ?>>
        %inserted_26 = tensor.insert %91 into %2[%c0] : tensor<1xf32>
        %92 = math.exp %inserted_26 : tensor<1xf32>
        %extracted_27 = tensor.extract %92[%c0] : tensor<1xf32>
        %93 = linalg.fill ins(%extracted_27 : f32) outs(%0 : tensor<32x128xf32>) -> tensor<32x128xf32>
        %94 = arith.mulf %arg26, %93 : tensor<32x128xf32>
        %broadcasted = linalg.broadcast ins(%89 : tensor<128xf32>) outs(%0 : tensor<32x128xf32>) dimensions = [0]
        %95 = arith.mulf %94, %broadcasted : tensor<32x128xf32>
        %96 = tensor.empty() : tensor<32xf32>
        %97 = linalg.fill ins(%cst_1 : f32) outs(%96 : tensor<32xf32>) -> tensor<32xf32>
        %reduced_28 = linalg.reduce ins(%95 : tensor<32x128xf32>) outs(%97 : tensor<32xf32>) dimensions = [1]
          (%in: f32, %init: f32) {
            %118 = arith.addf %in, %init : f32
            linalg.yield %118 : f32
          }
        %98 = arith.subf %75, %reduced_28 : tensor<32xf32>
        %reinterpret_cast_29 = memref.reinterpret_cast %arg6 to offset: [%63], sizes: [1], strides: [1] : memref<?xbf16> to memref<1xbf16, strided<[1], offset: ?>>
        %99 = memref.load %reinterpret_cast_29[%c0] : memref<1xbf16, strided<[1], offset: ?>>
        %100 = arith.extf %99 : bf16 to f32
        %101 = linalg.fill ins(%100 : f32) outs(%96 : tensor<32xf32>) -> tensor<32xf32>
        %102 = arith.mulf %98, %101 : tensor<32xf32>
        %broadcasted_30 = linalg.broadcast ins(%102 : tensor<32xf32>) outs(%0 : tensor<32x128xf32>) dimensions = [1]
        %103 = arith.mulf %broadcasted_30, %broadcasted : tensor<32x128xf32>
        %104 = arith.addf %94, %103 : tensor<32x128xf32>
        %broadcasted_31 = linalg.broadcast ins(%90 : tensor<128xf32>) outs(%0 : tensor<32x128xf32>) dimensions = [0]
        %105 = arith.mulf %104, %broadcasted_31 : tensor<32x128xf32>
        %reduced_32 = linalg.reduce ins(%105 : tensor<32x128xf32>) outs(%97 : tensor<32xf32>) dimensions = [1]
          (%in: f32, %init: f32) {
            %118 = arith.addf %in, %init : f32
            linalg.yield %118 : f32
          }
        %106 = arith.truncf %reduced_32 : tensor<32xf32> to tensor<32xbf16>
        %extracted_slice = tensor.extract_slice %106[0] [%39] [1] : tensor<32xbf16> to tensor<?xbf16>
        %subview_33 = memref.subview %reinterpret_cast_6[0] [%39] [1] : memref<32xbf16, strided<[1], offset: ?>> to memref<?xbf16, strided<[1], offset: ?>>
        bufferization.materialize_in_destination %extracted_slice in writable %subview_33 : (tensor<?xbf16>, memref<?xbf16, strided<[1], offset: ?>>) -> ()
        %107 = arith.addi %7, %arg19 : i64
        %108 = arith.muli %107, %c524288_i64 : i64
        %109 = arith.index_cast %108 : i64 to index
        %110 = arith.addi %109, %29 : index
        %111 = arith.addi %110, %33 : index
        %reinterpret_cast_34 = memref.reinterpret_cast %arg9 to offset: [%111], sizes: [32, 128], strides: [128, 1] : memref<?xf32> to memref<32x128xf32, strided<[128, 1], offset: ?>>
        %extracted_slice_35 = tensor.extract_slice %104[0, 0] [%46, %48] [1, 1] : tensor<32x128xf32> to tensor<?x?xf32>
        %subview_36 = memref.subview %reinterpret_cast_34[0, 0] [%46, %48] [1, 1] : memref<32x128xf32, strided<[128, 1], offset: ?>> to memref<?x?xf32, strided<[128, 1], offset: ?>>
        bufferization.materialize_in_destination %extracted_slice_35 in writable %subview_36 : (tensor<?x?xf32>, memref<?x?xf32, strided<[128, 1], offset: ?>>) -> ()
        %112 = arith.addi %arg20, %c4096_i32 : i32
        %113 = arith.addi %arg21, %c4096_i32 : i32
        %114 = arith.addi %arg25, %c4096_i32 : i32
        %115 = arith.addi %arg22, %c4096_i32 : i32
        %116 = arith.addi %arg23, %c32_i64 : i64
        %117 = arith.addi %arg24, %c32_i64 : i64
        scf.yield %112, %113, %115, %116, %117, %114, %104 : i32, i32, i32, i64, i64, i32, tensor<32x128xf32>
      }
    }
    return
  }
}
