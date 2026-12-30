module attributes {hacc.target = #hacc.target<"Ascend910B2">} {
  func.func @_single_gdn_graph_inputs(%arg0: memref<?xi8>, %arg1: memref<?xi8>, %arg2: memref<?xi32> {tt.tensor_kind = 0 : i32}, %arg3: memref<?xi32> {tt.tensor_kind = 0 : i32}, %arg4: memref<?xi32> {tt.tensor_kind = 1 : i32}, %arg5: memref<?xi32> {tt.tensor_kind = 1 : i32}, %arg6: memref<?xi32> {tt.tensor_kind = 1 : i32}, %arg7: i32, %arg8: i32, %arg9: i32, %arg10: i32, %arg11: i32, %arg12: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, global_kernel = "local", mix_mode = "aiv", parallel_mode = "simd"} {
    %c0 = arith.constant 0 : index
    %c0_i32 = arith.constant 0 : i32
    %0 = tensor.empty() : tensor<8xi32>
    %1 = linalg.fill ins(%c0_i32 : i32) outs(%0 : tensor<8xi32>) -> tensor<8xi32>
    %2 = tensor.empty() : tensor<1xi32>
    %3 = linalg.fill ins(%c0_i32 : i32) outs(%2 : tensor<1xi32>) -> tensor<1xi32>
    %4 = memref.load %arg2[%c0] : memref<?xi32>
    %5 = memref.load %arg3[%c0] : memref<?xi32>
    %reinterpret_cast = memref.reinterpret_cast %arg3 to offset: [1], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1], offset: 1>>
    %6 = memref.load %reinterpret_cast[%c0] : memref<1xi32, strided<[1], offset: 1>>
    %7 = arith.subi %6, %5 : i32
    %8 = linalg.fill ins(%7 : i32) outs(%0 : tensor<8xi32>) -> tensor<8xi32>
    %inserted_slice = tensor.insert_slice %3 into %8[0] [1] [1] : tensor<1xi32> into tensor<8xi32>
    %extracted_slice = tensor.extract_slice %inserted_slice[0] [2] [1] : tensor<8xi32> to tensor<2xi32>
    %inserted_slice_0 = tensor.insert_slice %extracted_slice into %1[0] [2] [1] : tensor<2xi32> into tensor<8xi32>
    %9 = linalg.fill ins(%5 : i32) outs(%0 : tensor<8xi32>) -> tensor<8xi32>
    %extracted_slice_1 = tensor.extract_slice %9[0] [1] [1] : tensor<8xi32> to tensor<1xi32>
    %inserted_slice_2 = tensor.insert_slice %extracted_slice_1 into %inserted_slice_0[0] [1] [1] : tensor<1xi32> into tensor<8xi32>
    %reinterpret_cast_3 = memref.reinterpret_cast %arg4 to offset: [0], sizes: [8], strides: [1] : memref<?xi32> to memref<8xi32, strided<[1]>>
    %10 = linalg.fill ins(%4 : i32) outs(%0 : tensor<8xi32>) -> tensor<8xi32>
    %extracted_slice_4 = tensor.extract_slice %10[0] [1] [1] : tensor<8xi32> to tensor<1xi32>
    %inserted_slice_5 = tensor.insert_slice %extracted_slice_4 into %1[0] [1] [1] : tensor<1xi32> into tensor<8xi32>
    %extracted_slice_6 = tensor.extract_slice %inserted_slice_5[0] [2] [1] : tensor<8xi32> to tensor<2xi32>
    %subview = memref.subview %reinterpret_cast_3[0] [2] [1] : memref<8xi32, strided<[1]>> to memref<2xi32, strided<[1]>>
    bufferization.materialize_in_destination %extracted_slice_6 in writable %subview : (tensor<2xi32>, memref<2xi32, strided<[1]>>) -> ()
    %reinterpret_cast_7 = memref.reinterpret_cast %arg5 to offset: [0], sizes: [8], strides: [1] : memref<?xi32> to memref<8xi32, strided<[1]>>
    %11 = linalg.fill ins(%6 : i32) outs(%0 : tensor<8xi32>) -> tensor<8xi32>
    %inserted_slice_8 = tensor.insert_slice %extracted_slice_1 into %11[0] [1] [1] : tensor<1xi32> into tensor<8xi32>
    %extracted_slice_9 = tensor.extract_slice %inserted_slice_8[0] [3] [1] : tensor<8xi32> to tensor<3xi32>
    %subview_10 = memref.subview %reinterpret_cast_7[0] [3] [1] : memref<8xi32, strided<[1]>> to memref<3xi32, strided<[1]>>
    bufferization.materialize_in_destination %extracted_slice_9 in writable %subview_10 : (tensor<3xi32>, memref<3xi32, strided<[1]>>) -> ()
    %reinterpret_cast_11 = memref.reinterpret_cast %arg6 to offset: [0], sizes: [8], strides: [1] : memref<?xi32> to memref<8xi32, strided<[1]>>
    %extracted_slice_12 = tensor.extract_slice %inserted_slice_2[0] [3] [1] : tensor<8xi32> to tensor<3xi32>
    %subview_13 = memref.subview %reinterpret_cast_11[0] [3] [1] : memref<8xi32, strided<[1]>> to memref<3xi32, strided<[1]>>
    bufferization.materialize_in_destination %extracted_slice_12 in writable %subview_13 : (tensor<3xi32>, memref<3xi32, strided<[1]>>) -> ()
    return
  }
}
