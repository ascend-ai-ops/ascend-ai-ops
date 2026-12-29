module attributes {hacc.target = #hacc.target<"Ascend910B2">} {
  func.func @_prepare_single_decode(%arg0: memref<?xi8>, %arg1: memref<?xi8>, %arg2: memref<?xi64> {tt.tensor_kind = 0 : i32}, %arg3: memref<?xi32> {tt.tensor_kind = 0 : i32}, %arg4: memref<?xi32> {tt.tensor_kind = 0 : i32}, %arg5: memref<?xi64> {tt.tensor_kind = 0 : i32}, %arg6: memref<?xi64> {tt.tensor_kind = 1 : i32}, %arg7: memref<?xi32> {tt.tensor_kind = 1 : i32}, %arg8: memref<?xi32> {tt.tensor_kind = 1 : i32}, %arg9: memref<?xi32> {tt.tensor_kind = 1 : i32}, %arg10: memref<?xi32> {tt.tensor_kind = 1 : i32}, %arg11: memref<?xi32> {tt.tensor_kind = 1 : i32}, %arg12: memref<?xi64> {tt.tensor_kind = 1 : i32}, %arg13: memref<?xi8> {tt.tensor_kind = 1 : i32}, %arg14: i32, %arg15: i32, %arg16: i32, %arg17: i32, %arg18: i32, %arg19: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, global_kernel = "local", mix_mode = "aiv", parallel_mode = "simd"} {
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
    %7 = memref.load %arg2[%c0] : memref<?xi64>
    %8 = arith.index_cast %7 : i64 to index
    %reinterpret_cast = memref.reinterpret_cast %arg3 to offset: [%8], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1], offset: ?>>
    %9 = memref.load %reinterpret_cast[%c0] : memref<1xi32, strided<[1], offset: ?>>
    %reinterpret_cast_0 = memref.reinterpret_cast %arg4 to offset: [%8], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1], offset: ?>>
    %10 = memref.load %reinterpret_cast_0[%c0] : memref<1xi32, strided<[1], offset: ?>>
    %11 = arith.addi %9, %c1_i32 : i32
    %12 = arith.extsi %9 : i32 to i64
    %inserted = tensor.insert %12 into %3[%c0] : tensor<1xi64>
    %reinterpret_cast_1 = memref.reinterpret_cast %arg6 to offset: [0], sizes: [1], strides: [1] : memref<?xi64> to memref<1xi64, strided<[1]>>
    bufferization.materialize_in_destination %inserted in writable %reinterpret_cast_1 : (tensor<1xi64>, memref<1xi64, strided<[1]>>) -> ()
    %inserted_2 = tensor.insert %11 into %0[%c0] : tensor<1xi32>
    %reinterpret_cast_3 = memref.reinterpret_cast %arg7 to offset: [0], sizes: [4], strides: [1] : memref<?xi32> to memref<4xi32, strided<[1]>>
    %13 = tensor.empty() : tensor<4xi32>
    %14 = linalg.fill ins(%c0_i32 : i32) outs(%13 : tensor<4xi32>) -> tensor<4xi32>
    %c0_4 = arith.constant 0 : index
    %inserted_5 = tensor.insert %11 into %14[%c0_4] : tensor<4xi32>
    bufferization.materialize_in_destination %inserted_5 in writable %reinterpret_cast_3 : (tensor<4xi32>, memref<4xi32, strided<[1]>>) -> ()
    %15 = arith.cmpi sgt, %11, %10 : i32
    scf.if %15 {
      %reinterpret_cast_15 = memref.reinterpret_cast %arg5 to offset: [%8], sizes: [1], strides: [1] : memref<?xi64> to memref<1xi64, strided<[1], offset: ?>>
      %20 = memref.load %reinterpret_cast_15[%c0] : memref<1xi64, strided<[1], offset: ?>>
      %21 = arith.trunci %20 : i64 to i32
      %inserted_16 = tensor.insert %21 into %0[%c0] : tensor<1xi32>
      %reinterpret_cast_17 = memref.reinterpret_cast %arg9 to offset: [0], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1]>>
      bufferization.materialize_in_destination %inserted_16 in writable %reinterpret_cast_17 : (tensor<1xi32>, memref<1xi32, strided<[1]>>) -> ()
    }
    %reinterpret_cast_6 = memref.reinterpret_cast %arg8 to offset: [0], sizes: [6], strides: [1] : memref<?xi32> to memref<6xi32, strided<[1]>>
    %16 = tensor.empty() : tensor<6xi32>
    %17 = linalg.fill ins(%c1_i32 : i32) outs(%16 : tensor<6xi32>) -> tensor<6xi32>
    %c0_7 = arith.constant 0 : index
    %inserted_8 = tensor.insert %c0_i32 into %17[%c0_7] : tensor<6xi32>
    bufferization.materialize_in_destination %inserted_8 in writable %reinterpret_cast_6 : (tensor<6xi32>, memref<6xi32, strided<[1]>>) -> ()
    %reinterpret_cast_9 = memref.reinterpret_cast %arg10 to offset: [0], sizes: [2], strides: [1] : memref<?xi32> to memref<2xi32, strided<[1]>>
    %18 = tensor.empty() : tensor<2xi32>
    %19 = linalg.fill ins(%c1_i32 : i32) outs(%18 : tensor<2xi32>) -> tensor<2xi32>
    %c0_10 = arith.constant 0 : index
    %inserted_11 = tensor.insert %c0_i32 into %19[%c0_10] : tensor<2xi32>
    bufferization.materialize_in_destination %inserted_11 in writable %reinterpret_cast_9 : (tensor<2xi32>, memref<2xi32, strided<[1]>>) -> ()
    %reinterpret_cast_12 = memref.reinterpret_cast %arg11 to offset: [0], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1]>>
    bufferization.materialize_in_destination %1 in writable %reinterpret_cast_12 : (tensor<1xi32>, memref<1xi32, strided<[1]>>) -> ()
    %reinterpret_cast_13 = memref.reinterpret_cast %arg12 to offset: [0], sizes: [1], strides: [1] : memref<?xi64> to memref<1xi64, strided<[1]>>
    bufferization.materialize_in_destination %4 in writable %reinterpret_cast_13 : (tensor<1xi64>, memref<1xi64, strided<[1]>>) -> ()
    %reinterpret_cast_14 = memref.reinterpret_cast %arg13 to offset: [0], sizes: [1], strides: [1] : memref<?xi8> to memref<1xi8, strided<[1]>>
    bufferization.materialize_in_destination %6 in writable %reinterpret_cast_14 : (tensor<1xi8>, memref<1xi8, strided<[1]>>) -> ()
    return
  }
}
