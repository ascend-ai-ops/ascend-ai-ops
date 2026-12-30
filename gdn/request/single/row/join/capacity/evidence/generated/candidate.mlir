module attributes {hacc.target = #hacc.target<"Ascend910B2">} {
  func.func @_gather_single_with_slots(%arg0: memref<?xi8>, %arg1: memref<?xi8>, %arg2: memref<?xi64> {tt.tensor_kind = 0 : i32}, %arg3: memref<?xi32> {tt.tensor_kind = 0 : i32}, %arg4: memref<?xi64> {tt.tensor_kind = 0 : i32}, %arg5: memref<?xi64> {tt.tensor_kind = 0 : i32}, %arg6: memref<?xi64> {tt.tensor_kind = 2 : i32}, %arg7: memref<?xi64> {tt.tensor_kind = 0 : i32}, %arg8: memref<?xi32> {tt.tensor_kind = 0 : i32}, %arg9: i32, %arg10: memref<?xi32> {tt.tensor_kind = 0 : i32}, %arg11: memref<?xi8> {tt.tensor_kind = 0 : i32}, %arg12: memref<?xi32> {tt.tensor_kind = 1 : i32}, %arg13: i32, %arg14: i32, %arg15: i32, %arg16: i32, %arg17: i32, %arg18: i32, %arg19: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, global_kernel = "local", mix_mode = "aiv", parallel_mode = "simd"} {
    %c1024_i32 = arith.constant 1024 : i32
    %c1024_i64 = arith.constant 1024 : i64
    %c0_i64 = arith.constant 0 : i64
    %c0_i8 = arith.constant 0 : i8
    %c1_i32 = arith.constant 1 : i32
    %c1024 = arith.constant 1024 : index
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %c512_i32 = arith.constant 512 : i32
    %c0_i32 = arith.constant 0 : i32
    %c-1_i32 = arith.constant -1 : i32
    %0 = tensor.empty() : tensor<512xi32>
    %1 = linalg.fill ins(%c-1_i32 : i32) outs(%0 : tensor<512xi32>) -> tensor<512xi32>
    %2 = tensor.empty() : tensor<1024xi32>
    %3 = linalg.fill ins(%c0_i32 : i32) outs(%2 : tensor<1024xi32>) -> tensor<1024xi32>
    %4 = arith.divsi %arg13, %c512_i32 : i32
    %5 = arith.cmpi sgt, %arg18, %c0_i32 : i32
    %6 = arith.cmpi slt, %arg18, %4 : i32
    %7 = arith.andi %5, %6 : i1
    scf.if %7 {
      %8 = arith.muli %arg17, %arg13 : i32
      %9 = arith.muli %arg18, %c512_i32 : i32
      %10 = arith.addi %8, %9 : i32
      %11 = arith.index_cast %10 : i32 to index
      %reinterpret_cast = memref.reinterpret_cast %arg12 to offset: [%11], sizes: [512], strides: [1] : memref<?xi32> to memref<512xi32, strided<[1], offset: ?>>
      bufferization.materialize_in_destination %1 in writable %reinterpret_cast : (tensor<512xi32>, memref<512xi32, strided<[1], offset: ?>>) -> ()
    } else {
      %8 = arith.index_cast %arg17 : i32 to index
      %reinterpret_cast = memref.reinterpret_cast %arg7 to offset: [%8], sizes: [1], strides: [1] : memref<?xi64> to memref<1xi64, strided<[1], offset: ?>>
      %9 = memref.load %reinterpret_cast[%c0] : memref<1xi64, strided<[1], offset: ?>>
      %reinterpret_cast_0 = memref.reinterpret_cast %arg6 to offset: [%8], sizes: [1], strides: [1] : memref<?xi64> to memref<1xi64, strided<[1], offset: ?>>
      %10 = memref.load %reinterpret_cast_0[%c0] : memref<1xi64, strided<[1], offset: ?>>
      %11 = arith.cmpi sge, %arg18, %4 : i32
      scf.if %11 {
        %12 = arith.subi %arg18, %4 : i32
        %13 = arith.addi %12, %c1_i32 : i32
        %14 = arith.extsi %13 : i32 to i64
        %15 = arith.muli %14, %9 : i64
        %16 = arith.index_cast %15 : i64 to index
        scf.for %arg20 = %c0_i64 to %9 step %c1024_i64  : i64 {
          %17 = arith.index_cast %arg20 : i64 to index
          %18 = arith.addi %16, %17 : index
          %c1023 = arith.constant 1023 : index
          %19 = arith.addi %18, %c1023 : index
          %c1_1 = arith.constant 1 : index
          %20 = arith.addi %19, %c1_1 : index
          %c0_2 = arith.constant 0 : index
          %21 = arith.maxsi %c0_2, %20 : index
          %22 = hivm.hir.pointer_cast(%10) [%21] : memref<?xi32>
          annotation.mark %22 {address_space = #hivm.address_space<gm>} : memref<?xi32>
          %reinterpret_cast_3 = memref.reinterpret_cast %22 to offset: [%18], sizes: [1024], strides: [1] : memref<?xi32> to memref<1024xi32, strided<[1], offset: ?>>
          %23 = arith.addi %17, %c1024 : index
          %24 = arith.index_cast %9 : i64 to index
          %25 = arith.maxsi %17, %24 : index
          %26 = arith.minsi %23, %25 : index
          %27 = arith.subi %26, %17 : index
          %extracted_slice = tensor.extract_slice %3[0] [%27] [1] : tensor<1024xi32> to tensor<?xi32>
          %subview = memref.subview %reinterpret_cast_3[0] [%27] [1] : memref<1024xi32, strided<[1], offset: ?>> to memref<?xi32, strided<[1], offset: ?>>
          bufferization.materialize_in_destination %extracted_slice in writable %subview : (tensor<?xi32>, memref<?xi32, strided<[1], offset: ?>>) -> ()
        }
      } else {
        %12 = memref.load %arg2[%c0] : memref<?xi64>
        %13 = arith.muli %arg17, %arg9 : i32
        %14 = arith.index_cast %13 : i32 to index
        %15 = arith.index_cast %12 : i64 to index
        %16 = arith.addi %14, %15 : index
        %reinterpret_cast_1 = memref.reinterpret_cast %arg8 to offset: [%16], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1], offset: ?>>
        %17 = memref.load %reinterpret_cast_1[%c0] : memref<1xi32, strided<[1], offset: ?>>
        %reinterpret_cast_2 = memref.reinterpret_cast %arg5 to offset: [%8], sizes: [1], strides: [1] : memref<?xi64> to memref<1xi64, strided<[1], offset: ?>>
        %18 = memref.load %reinterpret_cast_2[%c0] : memref<1xi64, strided<[1], offset: ?>>
        %19 = arith.muli %12, %9 : i64
        %20 = arith.index_cast %19 : i64 to index
        scf.for %arg20 = %c0_i32 to %17 step %c1024_i32  : i32 {
          %31 = arith.index_cast %arg20 : i32 to index
          %32 = arith.addi %20, %31 : index
          %c1023 = arith.constant 1023 : index
          %33 = arith.addi %32, %c1023 : index
          %c1_6 = arith.constant 1 : index
          %34 = arith.addi %33, %c1_6 : index
          %c0_7 = arith.constant 0 : index
          %35 = arith.maxsi %c0_7, %34 : index
          %36 = hivm.hir.pointer_cast(%18) [%35] : memref<?xi32>
          annotation.mark %36 {address_space = #hivm.address_space<gm>} : memref<?xi32>
          %reinterpret_cast_8 = memref.reinterpret_cast %36 to offset: [%32], sizes: [1024], strides: [1] : memref<?xi32> to memref<1024xi32, strided<[1], offset: ?>>
          %alloc = memref.alloc() : memref<1024xi32>
          %37 = arith.addi %31, %c1024 : index
          %38 = arith.index_cast %17 : i32 to index
          %39 = arith.maxsi %31, %38 : index
          %40 = arith.minsi %37, %39 : index
          %41 = arith.subi %40, %31 : index
          %42 = arith.cmpi slt, %41, %c1024 : index
          scf.if %42 {
            linalg.fill ins(%c0_i32 : i32) outs(%alloc : memref<1024xi32>)
          } {hivm.unlikely_condition}
          %subview = memref.subview %reinterpret_cast_8[0] [%41] [1] : memref<1024xi32, strided<[1], offset: ?>> to memref<?xi32, strided<[1], offset: ?>>
          %subview_9 = memref.subview %alloc[0] [%41] [1] : memref<1024xi32> to memref<?xi32, strided<[1]>>
          memref.copy %subview, %subview_9 : memref<?xi32, strided<[1], offset: ?>> to memref<?xi32, strided<[1]>>
          %43 = bufferization.to_tensor %alloc restrict writable : memref<1024xi32>
          %c1023_10 = arith.constant 1023 : index
          %44 = arith.addi %31, %c1023_10 : index
          %c1_11 = arith.constant 1 : index
          %45 = arith.addi %44, %c1_11 : index
          %c0_12 = arith.constant 0 : index
          %46 = arith.maxsi %c0_12, %45 : index
          %47 = hivm.hir.pointer_cast(%10) [%46] : memref<?xi32>
          annotation.mark %47 {address_space = #hivm.address_space<gm>} : memref<?xi32>
          %reinterpret_cast_13 = memref.reinterpret_cast %47 to offset: [%31], sizes: [1024], strides: [1] : memref<?xi32> to memref<1024xi32, strided<[1], offset: ?>>
          %extracted_slice_14 = tensor.extract_slice %43[0] [%41] [1] : tensor<1024xi32> to tensor<?xi32>
          %subview_15 = memref.subview %reinterpret_cast_13[0] [%41] [1] : memref<1024xi32, strided<[1], offset: ?>> to memref<?xi32, strided<[1], offset: ?>>
          bufferization.materialize_in_destination %extracted_slice_14 in writable %subview_15 : (tensor<?xi32>, memref<?xi32, strided<[1], offset: ?>>) -> ()
        }
        %reinterpret_cast_3 = memref.reinterpret_cast %arg3 to offset: [1], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1], offset: 1>>
        %21 = memref.load %reinterpret_cast_3[%c0] : memref<1xi32, strided<[1], offset: 1>>
        %22 = arith.cmpi eq, %21, %c1_i32 : i32
        %reinterpret_cast_4 = memref.reinterpret_cast %arg11 to offset: [%8], sizes: [1], strides: [1] : memref<?xi8> to memref<1xi8, strided<[1], offset: ?>>
        %23 = memref.load %reinterpret_cast_4[%c0] {was_bool_to_int8 = true} : memref<1xi8, strided<[1], offset: ?>>
        %24 = arith.extui %22 : i1 to i8
        %25 = arith.andi %24, %23 : i8
        %26 = arith.cmpi ne, %25, %c0_i8 : i8
        %27 = scf.if %26 -> (i32) {
          %reinterpret_cast_6 = memref.reinterpret_cast %arg10 to offset: [%8], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1], offset: ?>>
          %31 = memref.load %reinterpret_cast_6[%c0] : memref<1xi32, strided<[1], offset: ?>>
          %32 = memref.load %arg4[%c0] : memref<?xi64>
          %33 = arith.trunci %32 : i64 to i32
          %34 = arith.divsi %33, %31 : i32
          %35 = arith.extsi %34 : i32 to i64
          %36 = arith.cmpi slt, %35, %9 : i64
          %37 = arith.index_cast %34 : i32 to index
          %38 = arith.addi %20, %37 : index
          %c1_7 = arith.constant 1 : index
          %39 = arith.index_cast %38 : index to i64
          %c4_i64 = arith.constant 4 : i64
          %40 = arith.muli %39, %c4_i64 : i64
          %41 = arith.addi %18, %40 : i64
          %42 = hivm.hir.pointer_cast(%41) [%c1_7] : memref<?xi32>
          annotation.mark %42 {address_space = #hivm.address_space<gm>} : memref<?xi32>
          %reinterpret_cast_8 = memref.reinterpret_cast %42 to offset: [0], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1]>>
          %43 = scf.if %36 -> (i32) {
            %50 = memref.load %reinterpret_cast_8[%c0] : memref<1xi32, strided<[1]>>
            scf.yield %50 : i32
          } else {
            scf.yield %c0_i32 : i32
          }
          %44 = arith.sitofp %43 : i32 to f32
          %45 = arith.fptosi %44 : f32 to i32
          %46 = arith.muli %45, %31 : i32
          %47 = arith.muli %34, %31 : i32
          %48 = arith.subi %33, %47 : i32
          %49 = arith.addi %46, %48 : i32
          scf.yield %49 : i32
        } else {
          scf.yield %c-1_i32 : i32
        }
        %28 = arith.muli %arg17, %arg13 : i32
        %29 = arith.index_cast %28 : i32 to index
        %reinterpret_cast_5 = memref.reinterpret_cast %arg12 to offset: [%29], sizes: [512], strides: [1] : memref<?xi32> to memref<512xi32, strided<[1], offset: ?>>
        %30 = linalg.fill ins(%27 : i32) outs(%0 : tensor<512xi32>) -> tensor<512xi32>
        %extracted_slice = tensor.extract_slice %30[0] [1] [1] : tensor<512xi32> to tensor<1xi32>
        %inserted_slice = tensor.insert_slice %extracted_slice into %1[0] [1] [1] : tensor<1xi32> into tensor<512xi32>
        bufferization.materialize_in_destination %inserted_slice in writable %reinterpret_cast_5 : (tensor<512xi32>, memref<512xi32, strided<[1], offset: ?>>) -> ()
      }
    }
    return
  }
}
