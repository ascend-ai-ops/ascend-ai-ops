module attributes {hacc.target = #hacc.target<"Ascend910B2">} {
  func.func @_prepare_single_decode(%arg0: memref<?xi8>, %arg1: memref<?xi8>, %arg2: i32, %arg3: memref<?xi64> {tt.tensor_kind = 1 : i32}, %arg4: memref<?xi32> {tt.tensor_kind = 0 : i32}, %arg5: memref<?xi32> {tt.tensor_kind = 0 : i32}, %arg6: memref<?xi64> {tt.tensor_kind = 0 : i32}, %arg7: memref<?xi64> {tt.tensor_kind = 1 : i32}, %arg8: memref<?xi32> {tt.tensor_kind = 1 : i32}, %arg9: memref<?xi32> {tt.tensor_kind = 1 : i32}, %arg10: memref<?xi32> {tt.tensor_kind = 1 : i32}, %arg11: memref<?xi32> {tt.tensor_kind = 1 : i32}, %arg12: memref<?xi32> {tt.tensor_kind = 1 : i32}, %arg13: memref<?xi64> {tt.tensor_kind = 1 : i32}, %arg14: memref<?xi8> {tt.tensor_kind = 1 : i32}, %arg15: i32, %arg16: i32, %arg17: i32, %arg18: i32, %arg19: i32, %arg20: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, global_kernel = "local", mix_mode = "aiv", parallel_mode = "simd"} {
    %c0_i8 = arith.constant 0 : i8
    %c0_i64 = arith.constant 0 : i64
    %c0 = arith.constant 0 : index
    %c1_i32 = arith.constant 1 : i32
    %c0_i32 = arith.constant 0 : i32
    %0 = tensor.empty() : tensor<1xi32>
    %1 = linalg.fill ins(%c0_i32 : i32) outs(%0 : tensor<1xi32>) -> tensor<1xi32>
    %2 = linalg.fill ins(%c1_i32 : i32) outs(%0 : tensor<1xi32>) -> tensor<1xi32>
    %3 = tensor.empty() : tensor<1xi64>
    %4 = linalg.fill ins(%c0_i64 : i64) outs(%3 : tensor<1xi64>) -> tensor<1xi64>
    %5 = tensor.empty() : tensor<1xi8>
    %6 = linalg.fill ins(%c0_i8 : i8) outs(%5 : tensor<1xi8>) -> tensor<1xi8>
    %7 = arith.extsi %arg2 : i32 to i64
    %inserted = tensor.insert %7 into %3[%c0] : tensor<1xi64>
    %reinterpret_cast = memref.reinterpret_cast %arg3 to offset: [0], sizes: [1], strides: [1] : memref<?xi64> to memref<1xi64, strided<[1]>>
    bufferization.materialize_in_destination %inserted in writable %reinterpret_cast : (tensor<1xi64>, memref<1xi64, strided<[1]>>) -> ()
    %8 = arith.index_cast %arg2 : i32 to index
    %reinterpret_cast_0 = memref.reinterpret_cast %arg4 to offset: [%8], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1], offset: ?>>
    %9 = memref.load %reinterpret_cast_0[%c0] : memref<1xi32, strided<[1], offset: ?>>
    %reinterpret_cast_1 = memref.reinterpret_cast %arg5 to offset: [%8], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1], offset: ?>>
    %10 = memref.load %reinterpret_cast_1[%c0] : memref<1xi32, strided<[1], offset: ?>>
    %11 = arith.addi %9, %c1_i32 : i32
    %12 = arith.extsi %9 : i32 to i64
    %inserted_2 = tensor.insert %12 into %3[%c0] : tensor<1xi64>
    %reinterpret_cast_3 = memref.reinterpret_cast %arg7 to offset: [0], sizes: [1], strides: [1] : memref<?xi64> to memref<1xi64, strided<[1]>>
    bufferization.materialize_in_destination %inserted_2 in writable %reinterpret_cast_3 : (tensor<1xi64>, memref<1xi64, strided<[1]>>) -> ()
    %inserted_4 = tensor.insert %11 into %0[%c0] : tensor<1xi32>
    %reinterpret_cast_5 = memref.reinterpret_cast %arg8 to offset: [0], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1]>>
    bufferization.materialize_in_destination %inserted_4 in writable %reinterpret_cast_5 : (tensor<1xi32>, memref<1xi32, strided<[1]>>) -> ()
    %reinterpret_cast_6 = memref.reinterpret_cast %arg8 to offset: [1], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1], offset: 1>>
    bufferization.materialize_in_destination %1 in writable %reinterpret_cast_6 : (tensor<1xi32>, memref<1xi32, strided<[1], offset: 1>>) -> ()
    %reinterpret_cast_7 = memref.reinterpret_cast %arg8 to offset: [2], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1], offset: 2>>
    bufferization.materialize_in_destination %1 in writable %reinterpret_cast_7 : (tensor<1xi32>, memref<1xi32, strided<[1], offset: 2>>) -> ()
    %reinterpret_cast_8 = memref.reinterpret_cast %arg8 to offset: [3], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1], offset: 3>>
    bufferization.materialize_in_destination %1 in writable %reinterpret_cast_8 : (tensor<1xi32>, memref<1xi32, strided<[1], offset: 3>>) -> ()
    %13 = arith.cmpi sgt, %11, %10 : i32
    scf.if %13 {
      %reinterpret_cast_20 = memref.reinterpret_cast %arg6 to offset: [%8], sizes: [1], strides: [1] : memref<?xi64> to memref<1xi64, strided<[1], offset: ?>>
      %14 = memref.load %reinterpret_cast_20[%c0] : memref<1xi64, strided<[1], offset: ?>>
      %15 = arith.trunci %14 : i64 to i32
      %inserted_21 = tensor.insert %15 into %0[%c0] : tensor<1xi32>
      %reinterpret_cast_22 = memref.reinterpret_cast %arg10 to offset: [0], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1]>>
      bufferization.materialize_in_destination %inserted_21 in writable %reinterpret_cast_22 : (tensor<1xi32>, memref<1xi32, strided<[1]>>) -> ()
    }
    %reinterpret_cast_9 = memref.reinterpret_cast %arg9 to offset: [0], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1]>>
    bufferization.materialize_in_destination %1 in writable %reinterpret_cast_9 : (tensor<1xi32>, memref<1xi32, strided<[1]>>) -> ()
    %reinterpret_cast_10 = memref.reinterpret_cast %arg9 to offset: [1], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1], offset: 1>>
    bufferization.materialize_in_destination %2 in writable %reinterpret_cast_10 : (tensor<1xi32>, memref<1xi32, strided<[1], offset: 1>>) -> ()
    %reinterpret_cast_11 = memref.reinterpret_cast %arg9 to offset: [2], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1], offset: 2>>
    bufferization.materialize_in_destination %2 in writable %reinterpret_cast_11 : (tensor<1xi32>, memref<1xi32, strided<[1], offset: 2>>) -> ()
    %reinterpret_cast_12 = memref.reinterpret_cast %arg9 to offset: [3], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1], offset: 3>>
    bufferization.materialize_in_destination %2 in writable %reinterpret_cast_12 : (tensor<1xi32>, memref<1xi32, strided<[1], offset: 3>>) -> ()
    %reinterpret_cast_13 = memref.reinterpret_cast %arg9 to offset: [4], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1], offset: 4>>
    bufferization.materialize_in_destination %2 in writable %reinterpret_cast_13 : (tensor<1xi32>, memref<1xi32, strided<[1], offset: 4>>) -> ()
    %reinterpret_cast_14 = memref.reinterpret_cast %arg9 to offset: [5], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1], offset: 5>>
    bufferization.materialize_in_destination %2 in writable %reinterpret_cast_14 : (tensor<1xi32>, memref<1xi32, strided<[1], offset: 5>>) -> ()
    %reinterpret_cast_15 = memref.reinterpret_cast %arg11 to offset: [0], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1]>>
    bufferization.materialize_in_destination %1 in writable %reinterpret_cast_15 : (tensor<1xi32>, memref<1xi32, strided<[1]>>) -> ()
    %reinterpret_cast_16 = memref.reinterpret_cast %arg11 to offset: [1], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1], offset: 1>>
    bufferization.materialize_in_destination %2 in writable %reinterpret_cast_16 : (tensor<1xi32>, memref<1xi32, strided<[1], offset: 1>>) -> ()
    %reinterpret_cast_17 = memref.reinterpret_cast %arg12 to offset: [0], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1]>>
    bufferization.materialize_in_destination %1 in writable %reinterpret_cast_17 : (tensor<1xi32>, memref<1xi32, strided<[1]>>) -> ()
    %reinterpret_cast_18 = memref.reinterpret_cast %arg13 to offset: [0], sizes: [1], strides: [1] : memref<?xi64> to memref<1xi64, strided<[1]>>
    bufferization.materialize_in_destination %4 in writable %reinterpret_cast_18 : (tensor<1xi64>, memref<1xi64, strided<[1]>>) -> ()
    %reinterpret_cast_19 = memref.reinterpret_cast %arg14 to offset: [0], sizes: [1], strides: [1] : memref<?xi8> to memref<1xi8, strided<[1]>>
    bufferization.materialize_in_destination %6 in writable %reinterpret_cast_19 : (tensor<1xi8>, memref<1xi8, strided<[1]>>) -> ()
    return
  }
}
