module attributes {hacc.target = #hacc.target<"Ascend910B2">} {
  func.func @fused_gdn_prepare_kernel(%arg0: memref<?xi8>, %arg1: memref<?xi8>, %arg2: memref<?xbf16> {tt.tensor_kind = 1 : i32}, %arg3: memref<?xbf16> {tt.tensor_kind = 1 : i32}, %arg4: memref<?xbf16> {tt.tensor_kind = 1 : i32}, %arg5: memref<?xbf16> {tt.tensor_kind = 1 : i32}, %arg6: memref<?xbf16> {tt.tensor_kind = 0 : i32}, %arg7: memref<?xbf16> {tt.tensor_kind = 0 : i32}, %arg8: i32, %arg9: i32, %arg10: i32, %arg11: i32, %arg12: i32, %arg13: i32, %arg14: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, global_kernel = "local", mix_mode = "aiv", parallel_mode = "simd"} {
    %c64_i64 = arith.constant 64 : i64
    %c128_i64 = arith.constant 128 : i64
    %c32 = arith.constant 32 : index
    %c4096 = arith.constant 4096 : index
    %cst = arith.constant 0.000000e+00 : bf16
    %c8192 = arith.constant 8192 : index
    %c2 = arith.constant 2 : index
    %c0 = arith.constant 0 : index
    %c2_i64 = arith.constant 2 : i64
    %c8192_i32 = arith.constant 8192 : i32
    %c0_i32 = arith.constant 0 : i32
    %c24576_i64 = arith.constant 24576 : i64
    %c16384_i64 = arith.constant 16384 : i64
    %c8192_i64 = arith.constant 8192 : i64
    %0 = tensor.empty() : tensor<2x4096xbf16>
    %1 = linalg.fill ins(%cst : bf16) outs(%0 : tensor<2x4096xbf16>) -> tensor<2x4096xbf16>
    %2 = arith.extsi %arg12 : i32 to i64
    %3 = arith.muli %2, %c2_i64 : i64
    %4 = arith.muli %arg13, %c8192_i32 : i32
    %5 = arith.index_cast %4 : i32 to index
    %6 = arith.extsi %arg8 : i32 to i64
    %7 = arith.subi %6, %3 : i64
    %8 = arith.muli %2, %c24576_i64 : i64
    %9 = arith.index_cast %8 : i64 to index
    %10 = arith.addi %9, %5 : index
    %reinterpret_cast = memref.reinterpret_cast %arg6 to offset: [%10], sizes: [2, 8192], strides: [12288, 1] : memref<?xbf16> to memref<2x8192xbf16, strided<[12288, 1], offset: ?>>
    %alloc = memref.alloc() : memref<2x8192xbf16>
    %11 = arith.index_cast %7 : i64 to index
    %12 = arith.maxsi %11, %c0 : index
    %13 = arith.minsi %12, %c2 : index
    %14 = arith.addi %5, %c8192 : index
    %15 = arith.maxsi %5, %c8192 : index
    %16 = arith.minsi %14, %15 : index
    %17 = arith.subi %16, %5 : index
    %18 = arith.minsi %13, %c2 : index
    %19 = arith.maxsi %18, %c0 : index
    %20 = arith.minsi %17, %c8192 : index
    %21 = arith.maxsi %20, %c0 : index
    %22 = arith.cmpi slt, %19, %c2 : index
    %23 = arith.cmpi slt, %21, %c8192 : index
    %24 = arith.ori %22, %23 : i1
    scf.if %24 {
      linalg.fill ins(%cst : bf16) outs(%alloc : memref<2x8192xbf16>)
    } {hivm.unlikely_condition}
    %subview = memref.subview %reinterpret_cast[0, 0] [%19, %21] [1, 1] : memref<2x8192xbf16, strided<[12288, 1], offset: ?>> to memref<?x?xbf16, strided<[12288, 1], offset: ?>>
    %subview_0 = memref.subview %alloc[0, 0] [%19, %21] [1, 1] : memref<2x8192xbf16> to memref<?x?xbf16, strided<[8192, 1]>>
    memref.copy %subview, %subview_0 : memref<?x?xbf16, strided<[12288, 1], offset: ?>> to memref<?x?xbf16, strided<[8192, 1]>>
    %25 = bufferization.to_tensor %alloc restrict writable : memref<2x8192xbf16>
    %26 = arith.muli %2, %c16384_i64 : i64
    %27 = arith.index_cast %26 : i64 to index
    %28 = arith.addi %27, %5 : index
    %reinterpret_cast_1 = memref.reinterpret_cast %arg2 to offset: [%28], sizes: [2, 8192], strides: [8192, 1] : memref<?xbf16> to memref<2x8192xbf16, strided<[8192, 1], offset: ?>>
    %extracted_slice = tensor.extract_slice %25[0, 0] [%19, %21] [1, 1] : tensor<2x8192xbf16> to tensor<?x?xbf16>
    %subview_2 = memref.subview %reinterpret_cast_1[0, 0] [%19, %21] [1, 1] : memref<2x8192xbf16, strided<[8192, 1], offset: ?>> to memref<?x?xbf16, strided<[8192, 1], offset: ?>>
    bufferization.materialize_in_destination %extracted_slice in writable %subview_2 : (tensor<?x?xbf16>, memref<?x?xbf16, strided<[8192, 1], offset: ?>>) -> ()
    %29 = arith.muli %2, %c8192_i64 : i64
    %30 = arith.index_cast %29 : i64 to index
    %31 = arith.addi %30, %5 : index
    %reinterpret_cast_3 = memref.reinterpret_cast %arg5 to offset: [%31], sizes: [2, 4096], strides: [4096, 1] : memref<?xbf16> to memref<2x4096xbf16, strided<[4096, 1], offset: ?>>
    %32 = arith.addi %5, %c4096 : index
    %33 = arith.maxsi %5, %c4096 : index
    %34 = arith.minsi %32, %33 : index
    %35 = arith.subi %34, %5 : index
    %36 = arith.minsi %35, %c4096 : index
    %37 = arith.maxsi %36, %c0 : index
    %extracted_slice_4 = tensor.extract_slice %1[0, 0] [%19, %37] [1, 1] : tensor<2x4096xbf16> to tensor<?x?xbf16>
    %subview_5 = memref.subview %reinterpret_cast_3[0, 0] [%19, %37] [1, 1] : memref<2x4096xbf16, strided<[4096, 1], offset: ?>> to memref<?x?xbf16, strided<[4096, 1], offset: ?>>
    bufferization.materialize_in_destination %extracted_slice_4 in writable %subview_5 : (tensor<?x?xbf16>, memref<?x?xbf16, strided<[4096, 1], offset: ?>>) -> ()
    %38 = arith.cmpi eq, %arg13, %c0_i32 : i32
    %39 = arith.muli %2, %c128_i64 : i64
    %40 = arith.index_cast %39 : i64 to index
    %reinterpret_cast_6 = memref.reinterpret_cast %arg7 to offset: [%40], sizes: [2, 32], strides: [64, 1] : memref<?xbf16> to memref<2x32xbf16, strided<[64, 1], offset: ?>>
    %alloc_7 = memref.alloc() : memref<2x32xbf16>
    %41 = arith.index_castui %38 : i1 to index
    %42 = arith.muli %41, %c2 : index
    %43 = arith.muli %41, %c32 : index
    %44 = arith.minsi %19, %42 : index
    %45 = arith.maxsi %44, %c0 : index
    %46 = arith.minsi %43, %c32 : index
    %47 = arith.maxsi %46, %c0 : index
    %48 = arith.cmpi slt, %45, %c2 : index
    %49 = arith.cmpi slt, %47, %c32 : index
    %50 = arith.ori %48, %49 : i1
    scf.if %50 {
      linalg.fill ins(%cst : bf16) outs(%alloc_7 : memref<2x32xbf16>)
    } {hivm.unlikely_condition}
    %subview_8 = memref.subview %reinterpret_cast_6[0, 0] [%45, %47] [1, 1] : memref<2x32xbf16, strided<[64, 1], offset: ?>> to memref<?x?xbf16, strided<[64, 1], offset: ?>>
    %subview_9 = memref.subview %alloc_7[0, 0] [%45, %47] [1, 1] : memref<2x32xbf16> to memref<?x?xbf16, strided<[32, 1]>>
    memref.copy %subview_8, %subview_9 : memref<?x?xbf16, strided<[64, 1], offset: ?>> to memref<?x?xbf16, strided<[32, 1]>>
    %51 = bufferization.to_tensor %alloc_7 restrict writable : memref<2x32xbf16>
    %52 = arith.muli %2, %c64_i64 : i64
    %53 = arith.index_cast %52 : i64 to index
    %reinterpret_cast_10 = memref.reinterpret_cast %arg3 to offset: [%53], sizes: [2, 32], strides: [32, 1] : memref<?xbf16> to memref<2x32xbf16, strided<[32, 1], offset: ?>>
    %extracted_slice_11 = tensor.extract_slice %51[0, 0] [%45, %47] [1, 1] : tensor<2x32xbf16> to tensor<?x?xbf16>
    %subview_12 = memref.subview %reinterpret_cast_10[0, 0] [%45, %47] [1, 1] : memref<2x32xbf16, strided<[32, 1], offset: ?>> to memref<?x?xbf16, strided<[32, 1], offset: ?>>
    bufferization.materialize_in_destination %extracted_slice_11 in writable %subview_12 : (tensor<?x?xbf16>, memref<?x?xbf16, strided<[32, 1], offset: ?>>) -> ()
    %54 = arith.addi %40, %c32 : index
    %reinterpret_cast_13 = memref.reinterpret_cast %arg7 to offset: [%54], sizes: [2, 32], strides: [64, 1] : memref<?xbf16> to memref<2x32xbf16, strided<[64, 1], offset: ?>>
    %alloc_14 = memref.alloc() : memref<2x32xbf16>
    scf.if %50 {
      linalg.fill ins(%cst : bf16) outs(%alloc_14 : memref<2x32xbf16>)
    } {hivm.unlikely_condition}
    %subview_15 = memref.subview %reinterpret_cast_13[0, 0] [%45, %47] [1, 1] : memref<2x32xbf16, strided<[64, 1], offset: ?>> to memref<?x?xbf16, strided<[64, 1], offset: ?>>
    %subview_16 = memref.subview %alloc_14[0, 0] [%45, %47] [1, 1] : memref<2x32xbf16> to memref<?x?xbf16, strided<[32, 1]>>
    memref.copy %subview_15, %subview_16 : memref<?x?xbf16, strided<[64, 1], offset: ?>> to memref<?x?xbf16, strided<[32, 1]>>
    %55 = bufferization.to_tensor %alloc_14 restrict writable : memref<2x32xbf16>
    %reinterpret_cast_17 = memref.reinterpret_cast %arg4 to offset: [%53], sizes: [2, 32], strides: [32, 1] : memref<?xbf16> to memref<2x32xbf16, strided<[32, 1], offset: ?>>
    %extracted_slice_18 = tensor.extract_slice %55[0, 0] [%45, %47] [1, 1] : tensor<2x32xbf16> to tensor<?x?xbf16>
    %subview_19 = memref.subview %reinterpret_cast_17[0, 0] [%45, %47] [1, 1] : memref<2x32xbf16, strided<[32, 1], offset: ?>> to memref<?x?xbf16, strided<[32, 1], offset: ?>>
    bufferization.materialize_in_destination %extracted_slice_18 in writable %subview_19 : (tensor<?x?xbf16>, memref<?x?xbf16, strided<[32, 1], offset: ?>>) -> ()
    return
  }
}
