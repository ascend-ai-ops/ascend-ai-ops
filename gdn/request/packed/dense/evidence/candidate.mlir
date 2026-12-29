module attributes {hacc.target = #hacc.target<"Ascend910B2">} {
  func.func @_pack_live(%arg0: memref<?xi8>, %arg1: memref<?xi8>, %arg2: memref<?xbf16> {tt.tensor_kind = 1 : i32}, %arg3: memref<?xbf16> {tt.tensor_kind = 1 : i32}, %arg4: memref<?xbf16> {tt.tensor_kind = 1 : i32}, %arg5: memref<?xbf16> {tt.tensor_kind = 0 : i32}, %arg6: memref<?xbf16> {tt.tensor_kind = 0 : i32}, %arg7: i32, %arg8: i32, %arg9: i32, %arg10: i32, %arg11: i32, %arg12: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, global_kernel = "local", mix_mode = "aiv", parallel_mode = "simd"} {
    %c32 = arith.constant 32 : index
    %c64 = arith.constant 64 : index
    %c8192 = arith.constant 8192 : index
    %c12288 = arith.constant 12288 : index
    %c2_i32 = arith.constant 2 : i32
    %0 = arith.muli %arg10, %c2_i32 : i32
    %1 = arith.index_cast %0 : i32 to index
    %2 = arith.muli %1, %c12288 : index
    %3 = arith.muli %1, %c8192 : index
    %reinterpret_cast = memref.reinterpret_cast %arg2 to offset: [%3], sizes: [2, 8192], strides: [8192, 1] : memref<?xbf16> to memref<2x8192xbf16, strided<[8192, 1], offset: ?>>
    %reinterpret_cast_0 = memref.reinterpret_cast %arg5 to offset: [%2], sizes: [2, 8192], strides: [12288, 1] : memref<?xbf16> to memref<2x8192xbf16, strided<[12288, 1], offset: ?>>
    %alloc = memref.alloc() : memref<2x8192xbf16>
    memref.copy %reinterpret_cast_0, %alloc : memref<2x8192xbf16, strided<[12288, 1], offset: ?>> to memref<2x8192xbf16>
    %4 = bufferization.to_tensor %alloc restrict writable : memref<2x8192xbf16>
    bufferization.materialize_in_destination %4 in writable %reinterpret_cast : (tensor<2x8192xbf16>, memref<2x8192xbf16, strided<[8192, 1], offset: ?>>) -> ()
    %5 = arith.muli %1, %c64 : index
    %6 = arith.muli %1, %c32 : index
    %reinterpret_cast_1 = memref.reinterpret_cast %arg3 to offset: [%6], sizes: [2, 32], strides: [32, 1] : memref<?xbf16> to memref<2x32xbf16, strided<[32, 1], offset: ?>>
    %reinterpret_cast_2 = memref.reinterpret_cast %arg6 to offset: [%5], sizes: [2, 32], strides: [64, 1] : memref<?xbf16> to memref<2x32xbf16, strided<[64, 1], offset: ?>>
    %alloc_3 = memref.alloc() : memref<2x32xbf16>
    memref.copy %reinterpret_cast_2, %alloc_3 : memref<2x32xbf16, strided<[64, 1], offset: ?>> to memref<2x32xbf16>
    %7 = bufferization.to_tensor %alloc_3 restrict writable : memref<2x32xbf16>
    bufferization.materialize_in_destination %7 in writable %reinterpret_cast_1 : (tensor<2x32xbf16>, memref<2x32xbf16, strided<[32, 1], offset: ?>>) -> ()
    %reinterpret_cast_4 = memref.reinterpret_cast %arg4 to offset: [%6], sizes: [2, 32], strides: [32, 1] : memref<?xbf16> to memref<2x32xbf16, strided<[32, 1], offset: ?>>
    %8 = arith.addi %5, %c32 : index
    %reinterpret_cast_5 = memref.reinterpret_cast %arg6 to offset: [%8], sizes: [2, 32], strides: [64, 1] : memref<?xbf16> to memref<2x32xbf16, strided<[64, 1], offset: ?>>
    %alloc_6 = memref.alloc() : memref<2x32xbf16>
    memref.copy %reinterpret_cast_5, %alloc_6 : memref<2x32xbf16, strided<[64, 1], offset: ?>> to memref<2x32xbf16>
    %9 = bufferization.to_tensor %alloc_6 restrict writable : memref<2x32xbf16>
    bufferization.materialize_in_destination %9 in writable %reinterpret_cast_4 : (tensor<2x32xbf16>, memref<2x32xbf16, strided<[32, 1], offset: ?>>) -> ()
    return
  }
}
