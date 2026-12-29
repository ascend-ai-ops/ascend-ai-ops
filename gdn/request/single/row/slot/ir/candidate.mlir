module attributes {hacc.target = #hacc.target<"Ascend910B2">} {
  func.func @_one_slot_kernel(%arg0: memref<?xi8>, %arg1: memref<?xi8>, %arg2: memref<?xi64> {tt.tensor_kind = 0 : i32}, %arg3: memref<?xi32> {tt.tensor_kind = 0 : i32}, %arg4: memref<?xi64> {tt.tensor_kind = 0 : i32}, %arg5: memref<?xi64> {tt.tensor_kind = 0 : i32}, %arg6: memref<?xi64> {tt.tensor_kind = 0 : i32}, %arg7: memref<?xi32> {tt.tensor_kind = 0 : i32}, %arg8: memref<?xi8> {tt.tensor_kind = 0 : i32}, %arg9: memref<?xi32> {tt.tensor_kind = 1 : i32}, %arg10: i32, %arg11: i32, %arg12: i32, %arg13: i32, %arg14: i32, %arg15: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, global_kernel = "local", mix_mode = "aiv", parallel_mode = "simd"} {
    %c0_i64 = arith.constant 0 : i64
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %c1_i32 = arith.constant 1 : i32
    %c-1_i32 = arith.constant -1 : i32
    %c0_i32 = arith.constant 0 : i32
    %c0_i8 = arith.constant 0 : i8
    %c512_i32 = arith.constant 512 : i32
    %0 = tensor.empty() : tensor<512xi32>
    %1 = linalg.fill ins(%c-1_i32 : i32) outs(%0 : tensor<512xi32>) -> tensor<512xi32>
    %2 = memref.load %arg2[%c0] : memref<?xi64>
    %reinterpret_cast = memref.reinterpret_cast %arg3 to offset: [1], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1], offset: 1>>
    %3 = memref.load %reinterpret_cast[%c0] : memref<1xi32, strided<[1], offset: 1>>
    %4 = arith.cmpi sge, %2, %c0_i64 : i64
    %5 = arith.cmpi eq, %3, %c1_i32 : i32
    %6 = arith.andi %4, %5 : i1
    %7 = arith.index_cast %arg13 : i32 to index
    %reinterpret_cast_0 = memref.reinterpret_cast %arg8 to offset: [%7], sizes: [1], strides: [1] : memref<?xi8> to memref<1xi8, strided<[1], offset: ?>>
    %8 = memref.load %reinterpret_cast_0[%c0] {was_bool_to_int8 = true} : memref<1xi8, strided<[1], offset: ?>>
    %9 = arith.extui %6 : i1 to i8
    %10 = arith.andi %9, %8 : i8
    %11 = arith.cmpi ne, %10, %c0_i8 : i8
    %12 = scf.if %11 -> (i32) {
      %reinterpret_cast_2 = memref.reinterpret_cast %arg5 to offset: [%7], sizes: [1], strides: [1] : memref<?xi64> to memref<1xi64, strided<[1], offset: ?>>
      %16 = memref.load %reinterpret_cast_2[%c0] : memref<1xi64, strided<[1], offset: ?>>
      %reinterpret_cast_3 = memref.reinterpret_cast %arg6 to offset: [%7], sizes: [1], strides: [1] : memref<?xi64> to memref<1xi64, strided<[1], offset: ?>>
      %17 = memref.load %reinterpret_cast_3[%c0] : memref<1xi64, strided<[1], offset: ?>>
      %reinterpret_cast_4 = memref.reinterpret_cast %arg7 to offset: [%7], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1], offset: ?>>
      %18 = memref.load %reinterpret_cast_4[%c0] : memref<1xi32, strided<[1], offset: ?>>
      %19 = memref.load %arg4[%c0] : memref<?xi64>
      %20 = arith.trunci %19 : i64 to i32
      %21 = arith.divsi %20, %18 : i32
      %22 = arith.muli %21, %18 : i32
      %23 = arith.subi %20, %22 : i32
      %24 = arith.extsi %21 : i32 to i64
      %25 = arith.cmpi slt, %24, %17 : i64
      %26 = arith.muli %2, %17 : i64
      %27 = arith.index_cast %26 : i64 to index
      %28 = arith.index_cast %21 : i32 to index
      %29 = arith.addi %27, %28 : index
      %c1_5 = arith.constant 1 : index
      %30 = arith.index_cast %29 : index to i64
      %c4_i64 = arith.constant 4 : i64
      %31 = arith.muli %30, %c4_i64 : i64
      %32 = arith.addi %16, %31 : i64
      %33 = hivm.hir.pointer_cast(%32) [%c1_5] : memref<?xi32>
      annotation.mark %33 {address_space = #hivm.address_space<gm>} : memref<?xi32>
      %reinterpret_cast_6 = memref.reinterpret_cast %33 to offset: [0], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1]>>
      %34 = scf.if %25 -> (i32) {
        %39 = memref.load %reinterpret_cast_6[%c0] : memref<1xi32, strided<[1]>>
        scf.yield %39 : i32
      } else {
        scf.yield %c0_i32 : i32
      }
      %35 = arith.sitofp %34 : i32 to f32
      %36 = arith.fptosi %35 : f32 to i32
      %37 = arith.muli %36, %18 : i32
      %38 = arith.addi %37, %23 : i32
      scf.yield %38 : i32
    } else {
      scf.yield %c-1_i32 : i32
    }
    %13 = arith.muli %arg13, %c512_i32 : i32
    %14 = arith.index_cast %13 : i32 to index
    %reinterpret_cast_1 = memref.reinterpret_cast %arg9 to offset: [%14], sizes: [512], strides: [1] : memref<?xi32> to memref<512xi32, strided<[1], offset: ?>>
    %15 = linalg.fill ins(%12 : i32) outs(%0 : tensor<512xi32>) -> tensor<512xi32>
    %extracted_slice = tensor.extract_slice %15[0] [1] [1] : tensor<512xi32> to tensor<1xi32>
    %inserted_slice = tensor.insert_slice %extracted_slice into %1[0] [1] [1] : tensor<1xi32> into tensor<512xi32>
    bufferization.materialize_in_destination %inserted_slice in writable %reinterpret_cast_1 : (tensor<512xi32>, memref<512xi32, strided<[1], offset: ?>>) -> ()
    return
  }
}
