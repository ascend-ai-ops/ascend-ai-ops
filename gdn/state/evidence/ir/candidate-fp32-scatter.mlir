module attributes {hacc.target = #hacc.target<"Ascend910B2">} {
  func.func @_scatter_ssm_states_kernel(%arg0: memref<?xi8>, %arg1: memref<?xi8>, %arg2: memref<?xf32> {tt.tensor_kind = 1 : i32}, %arg3: memref<?xi32> {tt.tensor_kind = 0 : i32}, %arg4: memref<?xf32> {tt.tensor_kind = 0 : i32}, %arg5: i64, %arg6: i32, %arg7: i64, %arg8: i32, %arg9: i32, %arg10: i32, %arg11: i32, %arg12: i32, %arg13: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, global_kernel = "local", mix_mode = "aiv", parallel_mode = "simd"} {
    %cst = arith.constant 0.000000e+00 : f32
    %c524288 = arith.constant 524288 : index
    %c8192 = arith.constant 8192 : index
    %c0 = arith.constant 0 : index
    %c8192_i32 = arith.constant 8192 : i32
    %0 = arith.muli %arg11, %c8192_i32 : i32
    %1 = arith.index_cast %0 : i32 to index
    %2 = arith.muli %arg12, %arg6 : i32
    %3 = arith.index_cast %2 : i32 to index
    %reinterpret_cast = memref.reinterpret_cast %arg3 to offset: [%3], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1], offset: ?>>
    %4 = memref.load %reinterpret_cast[%c0] : memref<1xi32, strided<[1], offset: ?>>
    %5 = arith.extsi %4 : i32 to i64
    %6 = arith.extsi %arg12 : i32 to i64
    %7 = arith.muli %6, %arg7 : i64
    %8 = arith.index_cast %7 : i64 to index
    %9 = arith.addi %8, %1 : index
    %reinterpret_cast_0 = memref.reinterpret_cast %arg4 to offset: [%9], sizes: [8192], strides: [1] : memref<?xf32> to memref<8192xf32, strided<[1], offset: ?>>
    %alloc = memref.alloc() : memref<8192xf32>
    %10 = arith.addi %1, %c8192 : index
    %11 = arith.maxsi %1, %c524288 : index
    %12 = arith.minsi %10, %11 : index
    %13 = arith.subi %12, %1 : index
    %14 = arith.cmpi slt, %13, %c8192 : index
    scf.if %14 {
      linalg.fill ins(%cst : f32) outs(%alloc : memref<8192xf32>)
    } {hivm.unlikely_condition}
    %subview = memref.subview %reinterpret_cast_0[0] [%13] [1] : memref<8192xf32, strided<[1], offset: ?>> to memref<?xf32, strided<[1], offset: ?>>
    %subview_1 = memref.subview %alloc[0] [%13] [1] : memref<8192xf32> to memref<?xf32, strided<[1]>>
    memref.copy %subview, %subview_1 : memref<?xf32, strided<[1], offset: ?>> to memref<?xf32, strided<[1]>>
    %15 = bufferization.to_tensor %alloc restrict writable : memref<8192xf32>
    %16 = arith.muli %5, %arg5 : i64
    %17 = arith.index_cast %16 : i64 to index
    %18 = arith.addi %17, %1 : index
    %reinterpret_cast_2 = memref.reinterpret_cast %arg2 to offset: [%18], sizes: [8192], strides: [1] : memref<?xf32> to memref<8192xf32, strided<[1], offset: ?>>
    %extracted_slice = tensor.extract_slice %15[0] [%13] [1] : tensor<8192xf32> to tensor<?xf32>
    %subview_3 = memref.subview %reinterpret_cast_2[0] [%13] [1] : memref<8192xf32, strided<[1], offset: ?>> to memref<?xf32, strided<[1], offset: ?>>
    bufferization.materialize_in_destination %extracted_slice in writable %subview_3 : (tensor<?xf32>, memref<?xf32, strided<[1], offset: ?>>) -> ()
    return
  }
}
