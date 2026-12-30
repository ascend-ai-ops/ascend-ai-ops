module attributes {hacc.target = #hacc.target<"Ascend910B2">} {
  func.func @_aligned_single_gdn_graph(%arg0: memref<?xi8>, %arg1: memref<?xi8>, %arg2: memref<?xi64> {tt.tensor_kind = 0 : i32}, %arg3: memref<?xi32> {tt.tensor_kind = 0 : i32}, %arg4: memref<?xi32> {tt.tensor_kind = 0 : i32}, %arg5: memref<?xi32> {tt.tensor_kind = 1 : i32}, %arg6: memref<?xi32> {tt.tensor_kind = 1 : i32}, %arg7: memref<?xi32> {tt.tensor_kind = 1 : i32}, %arg8: memref<?xi32> {tt.tensor_kind = 1 : i32}, %arg9: i32, %arg10: i32, %arg11: i32, %arg12: i32, %arg13: i32, %arg14: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, global_kernel = "local", mix_mode = "aiv", parallel_mode = "simd"} {
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %c1_i32 = arith.constant 1 : i32
    %c128_i32 = arith.constant 128 : i32
    %c0_i32 = arith.constant 0 : i32
    %0 = memref.load %arg3[%c0] : memref<?xi32>
    %1 = arith.subi %0, %c1_i32 : i32
    %2 = arith.divsi %1, %c128_i32 : i32
    %3 = arith.maxsi %2, %c0_i32 : i32
    %4 = memref.load %arg2[%c0] : memref<?xi64>
    %5 = arith.index_cast %3 : i32 to index
    %c1_0 = arith.constant 1 : index
    %6 = arith.index_cast %5 : index to i64
    %c4_i64 = arith.constant 4 : i64
    %7 = arith.muli %6, %c4_i64 : i64
    %8 = arith.addi %4, %7 : i64
    %9 = hivm.hir.pointer_cast(%8) [%c1_0] : memref<?xi32>
    annotation.mark %9 {address_space = #hivm.address_space<gm>} : memref<?xi32>
    %reinterpret_cast = memref.reinterpret_cast %9 to offset: [0], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1]>>
    %10 = memref.load %reinterpret_cast[%c0] : memref<1xi32, strided<[1]>>
    %11 = memref.load %arg4[%c0] : memref<?xi32>
    %reinterpret_cast_1 = memref.reinterpret_cast %arg4 to offset: [1], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1], offset: 1>>
    %12 = memref.load %reinterpret_cast_1[%c0] : memref<1xi32, strided<[1], offset: 1>>
    %13 = tensor.empty() : tensor<1xi32>
    %inserted = tensor.insert %10 into %13[%c0] : tensor<1xi32>
    %reinterpret_cast_2 = memref.reinterpret_cast %arg5 to offset: [0], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1]>>
    bufferization.materialize_in_destination %inserted in writable %reinterpret_cast_2 : (tensor<1xi32>, memref<1xi32, strided<[1]>>) -> ()
    %reinterpret_cast_3 = memref.reinterpret_cast %arg6 to offset: [0], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1]>>
    bufferization.materialize_in_destination %inserted in writable %reinterpret_cast_3 : (tensor<1xi32>, memref<1xi32, strided<[1]>>) -> ()
    %inserted_4 = tensor.insert %11 into %13[%c0] : tensor<1xi32>
    %reinterpret_cast_5 = memref.reinterpret_cast %arg7 to offset: [0], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1]>>
    bufferization.materialize_in_destination %inserted_4 in writable %reinterpret_cast_5 : (tensor<1xi32>, memref<1xi32, strided<[1]>>) -> ()
    %inserted_6 = tensor.insert %12 into %13[%c0] : tensor<1xi32>
    %reinterpret_cast_7 = memref.reinterpret_cast %arg7 to offset: [1], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1], offset: 1>>
    bufferization.materialize_in_destination %inserted_6 in writable %reinterpret_cast_7 : (tensor<1xi32>, memref<1xi32, strided<[1], offset: 1>>) -> ()
    %reinterpret_cast_8 = memref.reinterpret_cast %arg8 to offset: [0], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1]>>
    bufferization.materialize_in_destination %inserted_4 in writable %reinterpret_cast_8 : (tensor<1xi32>, memref<1xi32, strided<[1]>>) -> ()
    %14 = arith.subi %12, %11 : i32
    %inserted_9 = tensor.insert %14 into %13[%c0] : tensor<1xi32>
    %reinterpret_cast_10 = memref.reinterpret_cast %arg8 to offset: [1], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1], offset: 1>>
    bufferization.materialize_in_destination %inserted_9 in writable %reinterpret_cast_10 : (tensor<1xi32>, memref<1xi32, strided<[1], offset: 1>>) -> ()
    return
  }
}
