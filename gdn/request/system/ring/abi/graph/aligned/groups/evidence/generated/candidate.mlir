module attributes {hacc.target = #hacc.target<"Ascend910B2">} {
  func.func @_aligned_three_gdn_graph(%arg0: memref<?xi8>, %arg1: memref<?xi8>, %arg2: memref<?xi64> {tt.tensor_kind = 0 : i32}, %arg3: memref<?xi32> {tt.tensor_kind = 0 : i32}, %arg4: memref<?xi32> {tt.tensor_kind = 0 : i32}, %arg5: memref<?xi32> {tt.tensor_kind = 1 : i32}, %arg6: memref<?xi32> {tt.tensor_kind = 1 : i32}, %arg7: memref<?xi32> {tt.tensor_kind = 1 : i32}, %arg8: memref<?xi32> {tt.tensor_kind = 1 : i32}, %arg9: memref<?xi32> {tt.tensor_kind = 1 : i32}, %arg10: memref<?xi32> {tt.tensor_kind = 1 : i32}, %arg11: i32, %arg12: i32, %arg13: i32, %arg14: i32, %arg15: i32, %arg16: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, global_kernel = "local", mix_mode = "aiv", parallel_mode = "simd"} {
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
    %reinterpret_cast = memref.reinterpret_cast %arg2 to offset: [1], sizes: [1], strides: [1] : memref<?xi64> to memref<1xi64, strided<[1], offset: 1>>
    %5 = memref.load %reinterpret_cast[%c0] : memref<1xi64, strided<[1], offset: 1>>
    %reinterpret_cast_0 = memref.reinterpret_cast %arg2 to offset: [2], sizes: [1], strides: [1] : memref<?xi64> to memref<1xi64, strided<[1], offset: 2>>
    %6 = memref.load %reinterpret_cast_0[%c0] : memref<1xi64, strided<[1], offset: 2>>
    %7 = arith.index_cast %3 : i32 to index
    %c1_1 = arith.constant 1 : index
    %8 = arith.index_cast %7 : index to i64
    %c4_i64 = arith.constant 4 : i64
    %9 = arith.muli %8, %c4_i64 : i64
    %10 = arith.addi %4, %9 : i64
    %11 = hivm.hir.pointer_cast(%10) [%c1_1] : memref<?xi32>
    annotation.mark %11 {address_space = #hivm.address_space<gm>} : memref<?xi32>
    %reinterpret_cast_2 = memref.reinterpret_cast %11 to offset: [0], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1]>>
    %12 = memref.load %reinterpret_cast_2[%c0] : memref<1xi32, strided<[1]>>
    %c1_3 = arith.constant 1 : index
    %13 = arith.index_cast %7 : index to i64
    %c4_i64_4 = arith.constant 4 : i64
    %14 = arith.muli %13, %c4_i64_4 : i64
    %15 = arith.addi %5, %14 : i64
    %16 = hivm.hir.pointer_cast(%15) [%c1_3] : memref<?xi32>
    annotation.mark %16 {address_space = #hivm.address_space<gm>} : memref<?xi32>
    %reinterpret_cast_5 = memref.reinterpret_cast %16 to offset: [0], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1]>>
    %17 = memref.load %reinterpret_cast_5[%c0] : memref<1xi32, strided<[1]>>
    %c1_6 = arith.constant 1 : index
    %18 = arith.index_cast %7 : index to i64
    %c4_i64_7 = arith.constant 4 : i64
    %19 = arith.muli %18, %c4_i64_7 : i64
    %20 = arith.addi %6, %19 : i64
    %21 = hivm.hir.pointer_cast(%20) [%c1_6] : memref<?xi32>
    annotation.mark %21 {address_space = #hivm.address_space<gm>} : memref<?xi32>
    %reinterpret_cast_8 = memref.reinterpret_cast %21 to offset: [0], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1]>>
    %22 = memref.load %reinterpret_cast_8[%c0] : memref<1xi32, strided<[1]>>
    %23 = memref.load %arg4[%c0] : memref<?xi32>
    %reinterpret_cast_9 = memref.reinterpret_cast %arg4 to offset: [1], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1], offset: 1>>
    %24 = memref.load %reinterpret_cast_9[%c0] : memref<1xi32, strided<[1], offset: 1>>
    %25 = tensor.empty() : tensor<1xi32>
    %inserted = tensor.insert %12 into %25[%c0] : tensor<1xi32>
    %reinterpret_cast_10 = memref.reinterpret_cast %arg5 to offset: [0], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1]>>
    bufferization.materialize_in_destination %inserted in writable %reinterpret_cast_10 : (tensor<1xi32>, memref<1xi32, strided<[1]>>) -> ()
    %inserted_11 = tensor.insert %17 into %25[%c0] : tensor<1xi32>
    %reinterpret_cast_12 = memref.reinterpret_cast %arg5 to offset: [4], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1], offset: 4>>
    bufferization.materialize_in_destination %inserted_11 in writable %reinterpret_cast_12 : (tensor<1xi32>, memref<1xi32, strided<[1], offset: 4>>) -> ()
    %inserted_13 = tensor.insert %22 into %25[%c0] : tensor<1xi32>
    %reinterpret_cast_14 = memref.reinterpret_cast %arg5 to offset: [8], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1], offset: 8>>
    bufferization.materialize_in_destination %inserted_13 in writable %reinterpret_cast_14 : (tensor<1xi32>, memref<1xi32, strided<[1], offset: 8>>) -> ()
    %reinterpret_cast_15 = memref.reinterpret_cast %arg6 to offset: [0], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1]>>
    bufferization.materialize_in_destination %inserted in writable %reinterpret_cast_15 : (tensor<1xi32>, memref<1xi32, strided<[1]>>) -> ()
    %reinterpret_cast_16 = memref.reinterpret_cast %arg9 to offset: [0], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1]>>
    bufferization.materialize_in_destination %inserted_11 in writable %reinterpret_cast_16 : (tensor<1xi32>, memref<1xi32, strided<[1]>>) -> ()
    %reinterpret_cast_17 = memref.reinterpret_cast %arg10 to offset: [0], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1]>>
    bufferization.materialize_in_destination %inserted_13 in writable %reinterpret_cast_17 : (tensor<1xi32>, memref<1xi32, strided<[1]>>) -> ()
    %inserted_18 = tensor.insert %23 into %25[%c0] : tensor<1xi32>
    %reinterpret_cast_19 = memref.reinterpret_cast %arg7 to offset: [0], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1]>>
    bufferization.materialize_in_destination %inserted_18 in writable %reinterpret_cast_19 : (tensor<1xi32>, memref<1xi32, strided<[1]>>) -> ()
    %inserted_20 = tensor.insert %24 into %25[%c0] : tensor<1xi32>
    %reinterpret_cast_21 = memref.reinterpret_cast %arg7 to offset: [1], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1], offset: 1>>
    bufferization.materialize_in_destination %inserted_20 in writable %reinterpret_cast_21 : (tensor<1xi32>, memref<1xi32, strided<[1], offset: 1>>) -> ()
    %reinterpret_cast_22 = memref.reinterpret_cast %arg8 to offset: [0], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1]>>
    bufferization.materialize_in_destination %inserted_18 in writable %reinterpret_cast_22 : (tensor<1xi32>, memref<1xi32, strided<[1]>>) -> ()
    %26 = arith.subi %24, %23 : i32
    %inserted_23 = tensor.insert %26 into %25[%c0] : tensor<1xi32>
    %reinterpret_cast_24 = memref.reinterpret_cast %arg8 to offset: [1], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1], offset: 1>>
    bufferization.materialize_in_destination %inserted_23 in writable %reinterpret_cast_24 : (tensor<1xi32>, memref<1xi32, strided<[1], offset: 1>>) -> ()
    return
  }
}
