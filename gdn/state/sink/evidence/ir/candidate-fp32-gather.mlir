module attributes {hacc.target = #hacc.target<"Ascend910B2">} {
  func.func @_gather_ssm_states_kernel(%arg0: memref<?xi8>, %arg1: memref<?xi8>, %arg2: memref<?xf32> {tt.tensor_kind = 0 : i32}, %arg3: memref<?xi32> {tt.tensor_kind = 0 : i32}, %arg4: memref<?xi8> {tt.tensor_kind = 0 : i32}, %arg5: memref<?xf32> {tt.tensor_kind = 1 : i32}, %arg6: i64, %arg7: i32, %arg8: i32, %arg9: i32, %arg10: i32, %arg11: i32, %arg12: i32, %arg13: i32, %arg14: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, global_kernel = "local", mix_mode = "aiv", parallel_mode = "simd"} {
    %c0 = arith.constant 0 : index
    %c8192_i32 = arith.constant 8192 : i32
    %c524288_i32 = arith.constant 524288 : i32
    %c0_i8 = arith.constant 0 : i8
    %0 = arith.muli %arg12, %c8192_i32 : i32
    %1 = arith.index_cast %0 : i32 to index
    %2 = arith.muli %arg13, %arg8 : i32
    %3 = arith.index_cast %2 : i32 to index
    %reinterpret_cast = memref.reinterpret_cast %arg4 to offset: [%3], sizes: [1], strides: [1] : memref<?xi8> to memref<1xi8, strided<[1], offset: ?>>
    %4 = memref.load %reinterpret_cast[%c0] {was_bool_to_int8 = true} : memref<1xi8, strided<[1], offset: ?>>
    %5 = arith.cmpi ne, %4, %c0_i8 : i8
    scf.if %5 {
      %6 = arith.muli %arg13, %arg7 : i32
      %7 = arith.index_cast %6 : i32 to index
      %reinterpret_cast_0 = memref.reinterpret_cast %arg3 to offset: [%7], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1], offset: ?>>
      %8 = memref.load %reinterpret_cast_0[%c0] : memref<1xi32, strided<[1], offset: ?>>
      %9 = arith.extsi %8 : i32 to i64
      %10 = arith.muli %9, %arg6 : i64
      %11 = arith.index_cast %10 : i64 to index
      %12 = arith.addi %11, %1 : index
      %reinterpret_cast_1 = memref.reinterpret_cast %arg2 to offset: [%12], sizes: [8192], strides: [1] : memref<?xf32> to memref<8192xf32, strided<[1], offset: ?>>
      %alloc = memref.alloc() : memref<8192xf32>
      memref.copy %reinterpret_cast_1, %alloc : memref<8192xf32, strided<[1], offset: ?>> to memref<8192xf32>
      %13 = bufferization.to_tensor %alloc restrict writable : memref<8192xf32>
      %14 = arith.muli %arg13, %c524288_i32 : i32
      %15 = arith.index_cast %14 : i32 to index
      %16 = arith.addi %15, %1 : index
      %reinterpret_cast_2 = memref.reinterpret_cast %arg5 to offset: [%16], sizes: [8192], strides: [1] : memref<?xf32> to memref<8192xf32, strided<[1], offset: ?>>
      bufferization.materialize_in_destination %13 in writable %reinterpret_cast_2 : (tensor<8192xf32>, memref<8192xf32, strided<[1], offset: ?>>) -> ()
    } else {
      %6 = tensor.empty() : tensor<8192xf32>
      %cst = arith.constant 0.000000e+00 : f32
      %7 = linalg.fill ins(%cst : f32) outs(%6 : tensor<8192xf32>) -> tensor<8192xf32>
      %8 = arith.muli %arg13, %c524288_i32 : i32
      %9 = arith.index_cast %8 : i32 to index
      %10 = arith.addi %9, %1 : index
      %reinterpret_cast_0 = memref.reinterpret_cast %arg5 to offset: [%10], sizes: [8192], strides: [1] : memref<?xf32> to memref<8192xf32, strided<[1], offset: ?>>
      bufferization.materialize_in_destination %7 in writable %reinterpret_cast_0 : (tensor<8192xf32>, memref<8192xf32, strided<[1], offset: ?>>) -> ()
    }
    return
  }
}
