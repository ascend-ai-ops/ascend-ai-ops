module attributes {hacc.target = #hacc.target<"Ascend910B2">} {
  func.func @_gather_ssm_states_kernel(%arg0: memref<?xi8>, %arg1: memref<?xi8>, %arg2: memref<?xf32> {tt.tensor_kind = 0 : i32}, %arg3: memref<?xi32> {tt.tensor_kind = 0 : i32}, %arg4: memref<?xi8> {tt.tensor_kind = 0 : i32}, %arg5: memref<?xf32> {tt.tensor_kind = 1 : i32}, %arg6: i64, %arg7: i32, %arg8: i32, %arg9: i32, %arg10: i32, %arg11: i32, %arg12: i32, %arg13: i32, %arg14: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, global_kernel = "local", mix_mode = "aiv", parallel_mode = "simd"} {
    %cst = arith.constant 0.000000e+00 : f32
    %c524288 = arith.constant 524288 : index
    %c1024 = arith.constant 1024 : index
    %c0 = arith.constant 0 : index
    %c1024_i32 = arith.constant 1024 : i32
    %c524288_i32 = arith.constant 524288 : i32
    %c0_i8 = arith.constant 0 : i8
    %c0_i32 = arith.constant 0 : i32
    %0 = arith.muli %arg12, %c1024_i32 : i32
    %1 = arith.index_cast %0 : i32 to index
    %2 = arith.muli %arg13, %arg8 : i32
    %3 = arith.index_cast %2 : i32 to index
    %reinterpret_cast = memref.reinterpret_cast %arg4 to offset: [%3], sizes: [1], strides: [1] : memref<?xi8> to memref<1xi8, strided<[1], offset: ?>>
    %4 = memref.load %reinterpret_cast[%c0] {was_bool_to_int8 = true} : memref<1xi8, strided<[1], offset: ?>>
    %5 = arith.cmpi ne, %4, %c0_i8 : i8
    %6 = arith.muli %arg13, %arg7 : i32
    %7 = arith.index_cast %6 : i32 to index
    %reinterpret_cast_0 = memref.reinterpret_cast %arg3 to offset: [%7], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1], offset: ?>>
    %8 = scf.if %5 -> (i32) {
      %26 = memref.load %reinterpret_cast_0[%c0] : memref<1xi32, strided<[1], offset: ?>>
      scf.yield %26 : i32
    } else {
      scf.yield %c0_i32 : i32
    }
    %9 = arith.extsi %8 : i32 to i64
    %10 = arith.muli %9, %arg6 : i64
    %11 = arith.index_cast %10 : i64 to index
    %12 = arith.addi %11, %1 : index
    %reinterpret_cast_1 = memref.reinterpret_cast %arg2 to offset: [%12], sizes: [1024], strides: [1] : memref<?xf32> to memref<1024xf32, strided<[1], offset: ?>>
    %alloc = memref.alloc() : memref<1024xf32>
    %13 = arith.addi %1, %c1024 : index
    %14 = arith.maxsi %1, %c524288 : index
    %15 = arith.minsi %13, %14 : index
    %16 = arith.subi %15, %1 : index
    %17 = arith.index_castui %5 : i1 to index
    %18 = arith.muli %17, %c1024 : index
    %19 = arith.minsi %16, %18 : index
    %20 = arith.maxsi %19, %c0 : index
    %21 = arith.cmpi slt, %20, %c1024 : index
    scf.if %21 {
      linalg.fill ins(%cst : f32) outs(%alloc : memref<1024xf32>)
    } {hivm.unlikely_condition}
    %subview = memref.subview %reinterpret_cast_1[0] [%20] [1] : memref<1024xf32, strided<[1], offset: ?>> to memref<?xf32, strided<[1], offset: ?>>
    %subview_2 = memref.subview %alloc[0] [%20] [1] : memref<1024xf32> to memref<?xf32, strided<[1]>>
    memref.copy %subview, %subview_2 : memref<?xf32, strided<[1], offset: ?>> to memref<?xf32, strided<[1]>>
    %22 = bufferization.to_tensor %alloc restrict writable : memref<1024xf32>
    %23 = arith.muli %arg13, %c524288_i32 : i32
    %24 = arith.index_cast %23 : i32 to index
    %25 = arith.addi %24, %1 : index
    %reinterpret_cast_3 = memref.reinterpret_cast %arg5 to offset: [%25], sizes: [1024], strides: [1] : memref<?xf32> to memref<1024xf32, strided<[1], offset: ?>>
    %extracted_slice = tensor.extract_slice %22[0] [%16] [1] : tensor<1024xf32> to tensor<?xf32>
    %subview_4 = memref.subview %reinterpret_cast_3[0] [%16] [1] : memref<1024xf32, strided<[1], offset: ?>> to memref<?xf32, strided<[1], offset: ?>>
    bufferization.materialize_in_destination %extracted_slice in writable %subview_4 : (tensor<?xf32>, memref<?xf32, strided<[1], offset: ?>>) -> ()
    return
  }
}
