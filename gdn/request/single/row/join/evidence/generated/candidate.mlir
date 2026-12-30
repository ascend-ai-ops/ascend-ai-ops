module attributes {hacc.target = #hacc.target<"Ascend910B2">} {
  func.func @_gather_single_with_slots(%arg0: memref<?xi8>, %arg1: memref<?xi8>, %arg2: memref<?xi64> {tt.tensor_kind = 0 : i32}, %arg3: memref<?xi32> {tt.tensor_kind = 0 : i32}, %arg4: memref<?xi64> {tt.tensor_kind = 0 : i32}, %arg5: memref<?xi64> {tt.tensor_kind = 0 : i32}, %arg6: memref<?xi64> {tt.tensor_kind = 2 : i32}, %arg7: memref<?xi64> {tt.tensor_kind = 0 : i32}, %arg8: memref<?xi32> {tt.tensor_kind = 0 : i32}, %arg9: i32, %arg10: memref<?xi32> {tt.tensor_kind = 0 : i32}, %arg11: memref<?xi8> {tt.tensor_kind = 0 : i32}, %arg12: memref<?xi32> {tt.tensor_kind = 1 : i32}, %arg13: i32, %arg14: i32, %arg15: i32, %arg16: i32, %arg17: i32, %arg18: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, global_kernel = "local", mix_mode = "aiv", parallel_mode = "simd"} {
    %c1024_i32 = arith.constant 1024 : i32
    %c1024_i64 = arith.constant 1024 : i64
    %c0_i64 = arith.constant 0 : i64
    %c512_i32 = arith.constant 512 : i32
    %c0_i8 = arith.constant 0 : i8
    %c1_i32 = arith.constant 1 : i32
    %c-1_i32 = arith.constant -1 : i32
    %c1024 = arith.constant 1024 : index
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %c0_i32 = arith.constant 0 : i32
    %0 = tensor.empty() : tensor<1024xi32>
    %1 = linalg.fill ins(%c0_i32 : i32) outs(%0 : tensor<1024xi32>) -> tensor<1024xi32>
    %2 = tensor.empty() : tensor<512xi32>
    %3 = linalg.fill ins(%c-1_i32 : i32) outs(%2 : tensor<512xi32>) -> tensor<512xi32>
    %4 = arith.index_cast %arg16 : i32 to index
    %reinterpret_cast = memref.reinterpret_cast %arg7 to offset: [%4], sizes: [1], strides: [1] : memref<?xi64> to memref<1xi64, strided<[1], offset: ?>>
    %5 = memref.load %reinterpret_cast[%c0] : memref<1xi64, strided<[1], offset: ?>>
    %reinterpret_cast_0 = memref.reinterpret_cast %arg6 to offset: [%4], sizes: [1], strides: [1] : memref<?xi64> to memref<1xi64, strided<[1], offset: ?>>
    %6 = memref.load %reinterpret_cast_0[%c0] : memref<1xi64, strided<[1], offset: ?>>
    %7 = arith.extsi %arg17 : i32 to i64
    %8 = arith.muli %7, %5 : i64
    %9 = arith.index_cast %8 : i64 to index
    %10 = arith.cmpi ne, %arg17, %c0_i32 : i32
    scf.if %10 {
      scf.for %arg19 = %c0_i64 to %5 step %c1024_i64  : i64 {
        %11 = arith.index_cast %arg19 : i64 to index
        %12 = arith.addi %9, %11 : index
        %c1023 = arith.constant 1023 : index
        %13 = arith.addi %12, %c1023 : index
        %c1_1 = arith.constant 1 : index
        %14 = arith.addi %13, %c1_1 : index
        %c0_2 = arith.constant 0 : index
        %15 = arith.maxsi %c0_2, %14 : index
        %16 = hivm.hir.pointer_cast(%6) [%15] : memref<?xi32>
        annotation.mark %16 {address_space = #hivm.address_space<gm>} : memref<?xi32>
        %reinterpret_cast_3 = memref.reinterpret_cast %16 to offset: [%12], sizes: [1024], strides: [1] : memref<?xi32> to memref<1024xi32, strided<[1], offset: ?>>
        %17 = arith.addi %11, %c1024 : index
        %18 = arith.index_cast %5 : i64 to index
        %19 = arith.maxsi %11, %18 : index
        %20 = arith.minsi %17, %19 : index
        %21 = arith.subi %20, %11 : index
        %extracted_slice = tensor.extract_slice %1[0] [%21] [1] : tensor<1024xi32> to tensor<?xi32>
        %subview = memref.subview %reinterpret_cast_3[0] [%21] [1] : memref<1024xi32, strided<[1], offset: ?>> to memref<?xi32, strided<[1], offset: ?>>
        bufferization.materialize_in_destination %extracted_slice in writable %subview : (tensor<?xi32>, memref<?xi32, strided<[1], offset: ?>>) -> ()
      }
    } else {
      %11 = memref.load %arg2[%c0] : memref<?xi64>
      %12 = arith.muli %arg16, %arg9 : i32
      %13 = arith.index_cast %12 : i32 to index
      %14 = arith.index_cast %11 : i64 to index
      %15 = arith.addi %13, %14 : index
      %reinterpret_cast_1 = memref.reinterpret_cast %arg8 to offset: [%15], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1], offset: ?>>
      %16 = memref.load %reinterpret_cast_1[%c0] : memref<1xi32, strided<[1], offset: ?>>
      %reinterpret_cast_2 = memref.reinterpret_cast %arg5 to offset: [%4], sizes: [1], strides: [1] : memref<?xi64> to memref<1xi64, strided<[1], offset: ?>>
      %17 = memref.load %reinterpret_cast_2[%c0] : memref<1xi64, strided<[1], offset: ?>>
      %18 = arith.muli %11, %5 : i64
      %19 = arith.index_cast %18 : i64 to index
      scf.for %arg19 = %c0_i32 to %16 step %c1024_i32  : i32 {
        %30 = arith.index_cast %arg19 : i32 to index
        %31 = arith.addi %19, %30 : index
        %c1023 = arith.constant 1023 : index
        %32 = arith.addi %31, %c1023 : index
        %c1_6 = arith.constant 1 : index
        %33 = arith.addi %32, %c1_6 : index
        %c0_7 = arith.constant 0 : index
        %34 = arith.maxsi %c0_7, %33 : index
        %35 = hivm.hir.pointer_cast(%17) [%34] : memref<?xi32>
        annotation.mark %35 {address_space = #hivm.address_space<gm>} : memref<?xi32>
        %reinterpret_cast_8 = memref.reinterpret_cast %35 to offset: [%31], sizes: [1024], strides: [1] : memref<?xi32> to memref<1024xi32, strided<[1], offset: ?>>
        %alloc = memref.alloc() : memref<1024xi32>
        %36 = arith.addi %30, %c1024 : index
        %37 = arith.index_cast %16 : i32 to index
        %38 = arith.maxsi %30, %37 : index
        %39 = arith.minsi %36, %38 : index
        %40 = arith.subi %39, %30 : index
        %41 = arith.cmpi slt, %40, %c1024 : index
        scf.if %41 {
          linalg.fill ins(%c0_i32 : i32) outs(%alloc : memref<1024xi32>)
        } {hivm.unlikely_condition}
        %subview = memref.subview %reinterpret_cast_8[0] [%40] [1] : memref<1024xi32, strided<[1], offset: ?>> to memref<?xi32, strided<[1], offset: ?>>
        %subview_9 = memref.subview %alloc[0] [%40] [1] : memref<1024xi32> to memref<?xi32, strided<[1]>>
        memref.copy %subview, %subview_9 : memref<?xi32, strided<[1], offset: ?>> to memref<?xi32, strided<[1]>>
        %42 = bufferization.to_tensor %alloc restrict writable : memref<1024xi32>
        %43 = arith.addi %9, %30 : index
        %c1023_10 = arith.constant 1023 : index
        %44 = arith.addi %43, %c1023_10 : index
        %c1_11 = arith.constant 1 : index
        %45 = arith.addi %44, %c1_11 : index
        %c0_12 = arith.constant 0 : index
        %46 = arith.maxsi %c0_12, %45 : index
        %47 = hivm.hir.pointer_cast(%6) [%46] : memref<?xi32>
        annotation.mark %47 {address_space = #hivm.address_space<gm>} : memref<?xi32>
        %reinterpret_cast_13 = memref.reinterpret_cast %47 to offset: [%43], sizes: [1024], strides: [1] : memref<?xi32> to memref<1024xi32, strided<[1], offset: ?>>
        %extracted_slice_14 = tensor.extract_slice %42[0] [%40] [1] : tensor<1024xi32> to tensor<?xi32>
        %subview_15 = memref.subview %reinterpret_cast_13[0] [%40] [1] : memref<1024xi32, strided<[1], offset: ?>> to memref<?xi32, strided<[1], offset: ?>>
        bufferization.materialize_in_destination %extracted_slice_14 in writable %subview_15 : (tensor<?xi32>, memref<?xi32, strided<[1], offset: ?>>) -> ()
      }
      %reinterpret_cast_3 = memref.reinterpret_cast %arg3 to offset: [1], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1], offset: 1>>
      %20 = memref.load %reinterpret_cast_3[%c0] : memref<1xi32, strided<[1], offset: 1>>
      %21 = arith.cmpi eq, %20, %c1_i32 : i32
      %reinterpret_cast_4 = memref.reinterpret_cast %arg11 to offset: [%4], sizes: [1], strides: [1] : memref<?xi8> to memref<1xi8, strided<[1], offset: ?>>
      %22 = memref.load %reinterpret_cast_4[%c0] {was_bool_to_int8 = true} : memref<1xi8, strided<[1], offset: ?>>
      %23 = arith.extui %21 : i1 to i8
      %24 = arith.andi %23, %22 : i8
      %25 = arith.cmpi ne, %24, %c0_i8 : i8
      %26 = scf.if %25 -> (i32) {
        %reinterpret_cast_6 = memref.reinterpret_cast %arg10 to offset: [%4], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1], offset: ?>>
        %30 = memref.load %reinterpret_cast_6[%c0] : memref<1xi32, strided<[1], offset: ?>>
        %31 = memref.load %arg4[%c0] : memref<?xi64>
        %32 = arith.trunci %31 : i64 to i32
        %33 = arith.divsi %32, %30 : i32
        %34 = arith.extsi %33 : i32 to i64
        %35 = arith.cmpi slt, %34, %5 : i64
        %36 = arith.index_cast %33 : i32 to index
        %37 = arith.addi %19, %36 : index
        %c1_7 = arith.constant 1 : index
        %38 = arith.index_cast %37 : index to i64
        %c4_i64 = arith.constant 4 : i64
        %39 = arith.muli %38, %c4_i64 : i64
        %40 = arith.addi %17, %39 : i64
        %41 = hivm.hir.pointer_cast(%40) [%c1_7] : memref<?xi32>
        annotation.mark %41 {address_space = #hivm.address_space<gm>} : memref<?xi32>
        %reinterpret_cast_8 = memref.reinterpret_cast %41 to offset: [0], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1]>>
        %42 = scf.if %35 -> (i32) {
          %49 = memref.load %reinterpret_cast_8[%c0] : memref<1xi32, strided<[1]>>
          scf.yield %49 : i32
        } else {
          scf.yield %c0_i32 : i32
        }
        %43 = arith.sitofp %42 : i32 to f32
        %44 = arith.fptosi %43 : f32 to i32
        %45 = arith.muli %44, %30 : i32
        %46 = arith.muli %33, %30 : i32
        %47 = arith.subi %32, %46 : i32
        %48 = arith.addi %45, %47 : i32
        scf.yield %48 : i32
      } else {
        scf.yield %c-1_i32 : i32
      }
      %27 = arith.muli %arg16, %c512_i32 : i32
      %28 = arith.index_cast %27 : i32 to index
      %reinterpret_cast_5 = memref.reinterpret_cast %arg12 to offset: [%28], sizes: [512], strides: [1] : memref<?xi32> to memref<512xi32, strided<[1], offset: ?>>
      %29 = linalg.fill ins(%26 : i32) outs(%2 : tensor<512xi32>) -> tensor<512xi32>
      %extracted_slice = tensor.extract_slice %29[0] [1] [1] : tensor<512xi32> to tensor<1xi32>
      %inserted_slice = tensor.insert_slice %extracted_slice into %3[0] [1] [1] : tensor<1xi32> into tensor<512xi32>
      bufferization.materialize_in_destination %inserted_slice in writable %reinterpret_cast_5 : (tensor<512xi32>, memref<512xi32, strided<[1], offset: ?>>) -> ()
    }
    return
  }
}
