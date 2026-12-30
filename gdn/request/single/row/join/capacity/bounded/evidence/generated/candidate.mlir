module attributes {hacc.target = #hacc.target<"Ascend910B2">} {
  func.func @_gather_single_with_slots(%arg0: memref<?xi8>, %arg1: memref<?xi8>, %arg2: memref<?xi64> {tt.tensor_kind = 0 : i32}, %arg3: memref<?xi32> {tt.tensor_kind = 0 : i32}, %arg4: memref<?xi64> {tt.tensor_kind = 0 : i32}, %arg5: memref<?xi64> {tt.tensor_kind = 0 : i32}, %arg6: memref<?xi64> {tt.tensor_kind = 2 : i32}, %arg7: memref<?xi64> {tt.tensor_kind = 0 : i32}, %arg8: memref<?xi32> {tt.tensor_kind = 0 : i32}, %arg9: i32, %arg10: memref<?xi32> {tt.tensor_kind = 0 : i32}, %arg11: memref<?xi8> {tt.tensor_kind = 0 : i32}, %arg12: memref<?xi32> {tt.tensor_kind = 1 : i32}, %arg13: i32, %arg14: i32, %arg15: i32, %arg16: i32, %arg17: i32, %arg18: i32, %arg19: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, global_kernel = "local", mix_mode = "aiv", parallel_mode = "simd"} {
    %c1024_i64 = arith.constant 1024 : i64
    %c0_i64 = arith.constant 0 : i64
    %c1024_i32 = arith.constant 1024 : i32
    %c0_i8 = arith.constant 0 : i8
    %c0_i32 = arith.constant 0 : i32
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %c1024 = arith.constant 1024 : index
    %c512_i32 = arith.constant 512 : i32
    %c1_i32 = arith.constant 1 : i32
    %c-1_i32 = arith.constant -1 : i32
    %0 = tensor.empty() : tensor<1024xi32>
    %1 = linalg.fill ins(%c-1_i32 : i32) outs(%0 : tensor<1024xi32>) -> tensor<1024xi32>
    %2 = linalg.fill ins(%c0_i32 : i32) outs(%0 : tensor<1024xi32>) -> tensor<1024xi32>
    %3 = tensor.empty() : tensor<512xi32>
    %4 = linalg.fill ins(%c-1_i32 : i32) outs(%3 : tensor<512xi32>) -> tensor<512xi32>
    %5 = arith.cmpi sgt, %arg13, %c512_i32 : i32
    %6 = arith.subi %arg15, %c1_i32 : i32
    %7 = arith.cmpi eq, %arg18, %6 : i32
    %8 = arith.andi %5, %7 : i1
    scf.if %8 {
      %9 = arith.muli %arg17, %arg13 : i32
      %10 = arith.index_cast %9 : i32 to index
      scf.for %arg20 = %c512_i32 to %arg13 step %c1024_i32  : i32 {
        %11 = arith.index_cast %arg20 : i32 to index
        %12 = arith.addi %10, %11 : index
        %reinterpret_cast = memref.reinterpret_cast %arg12 to offset: [%12], sizes: [1024], strides: [1] : memref<?xi32> to memref<1024xi32, strided<[1], offset: ?>>
        %13 = arith.addi %11, %c1024 : index
        %14 = arith.index_cast %arg13 : i32 to index
        %15 = arith.maxsi %11, %14 : index
        %16 = arith.minsi %13, %15 : index
        %17 = arith.subi %16, %11 : index
        %extracted_slice = tensor.extract_slice %1[0] [%17] [1] : tensor<1024xi32> to tensor<?xi32>
        %subview = memref.subview %reinterpret_cast[0] [%17] [1] : memref<1024xi32, strided<[1], offset: ?>> to memref<?xi32, strided<[1], offset: ?>>
        bufferization.materialize_in_destination %extracted_slice in writable %subview : (tensor<?xi32>, memref<?xi32, strided<[1], offset: ?>>) -> ()
      }
    } else {
      %9 = arith.index_cast %arg17 : i32 to index
      %reinterpret_cast = memref.reinterpret_cast %arg7 to offset: [%9], sizes: [1], strides: [1] : memref<?xi64> to memref<1xi64, strided<[1], offset: ?>>
      %10 = memref.load %reinterpret_cast[%c0] : memref<1xi64, strided<[1], offset: ?>>
      %reinterpret_cast_0 = memref.reinterpret_cast %arg6 to offset: [%9], sizes: [1], strides: [1] : memref<?xi64> to memref<1xi64, strided<[1], offset: ?>>
      %11 = memref.load %reinterpret_cast_0[%c0] : memref<1xi64, strided<[1], offset: ?>>
      %12 = arith.cmpi ne, %arg18, %c0_i32 : i32
      scf.if %12 {
        %13 = arith.extsi %arg18 : i32 to i64
        %14 = arith.muli %13, %10 : i64
        %15 = arith.index_cast %14 : i64 to index
        scf.for %arg20 = %c0_i64 to %10 step %c1024_i64  : i64 {
          %16 = arith.index_cast %arg20 : i64 to index
          %17 = arith.addi %15, %16 : index
          %c1023 = arith.constant 1023 : index
          %18 = arith.addi %17, %c1023 : index
          %c1_1 = arith.constant 1 : index
          %19 = arith.addi %18, %c1_1 : index
          %c0_2 = arith.constant 0 : index
          %20 = arith.maxsi %c0_2, %19 : index
          %21 = hivm.hir.pointer_cast(%11) [%20] : memref<?xi32>
          annotation.mark %21 {address_space = #hivm.address_space<gm>} : memref<?xi32>
          %reinterpret_cast_3 = memref.reinterpret_cast %21 to offset: [%17], sizes: [1024], strides: [1] : memref<?xi32> to memref<1024xi32, strided<[1], offset: ?>>
          %22 = arith.addi %16, %c1024 : index
          %23 = arith.index_cast %10 : i64 to index
          %24 = arith.maxsi %16, %23 : index
          %25 = arith.minsi %22, %24 : index
          %26 = arith.subi %25, %16 : index
          %extracted_slice = tensor.extract_slice %2[0] [%26] [1] : tensor<1024xi32> to tensor<?xi32>
          %subview = memref.subview %reinterpret_cast_3[0] [%26] [1] : memref<1024xi32, strided<[1], offset: ?>> to memref<?xi32, strided<[1], offset: ?>>
          bufferization.materialize_in_destination %extracted_slice in writable %subview : (tensor<?xi32>, memref<?xi32, strided<[1], offset: ?>>) -> ()
        }
      } else {
        %13 = memref.load %arg2[%c0] : memref<?xi64>
        %14 = arith.muli %arg17, %arg9 : i32
        %15 = arith.index_cast %14 : i32 to index
        %16 = arith.index_cast %13 : i64 to index
        %17 = arith.addi %15, %16 : index
        %reinterpret_cast_1 = memref.reinterpret_cast %arg8 to offset: [%17], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1], offset: ?>>
        %18 = memref.load %reinterpret_cast_1[%c0] : memref<1xi32, strided<[1], offset: ?>>
        %reinterpret_cast_2 = memref.reinterpret_cast %arg5 to offset: [%9], sizes: [1], strides: [1] : memref<?xi64> to memref<1xi64, strided<[1], offset: ?>>
        %19 = memref.load %reinterpret_cast_2[%c0] : memref<1xi64, strided<[1], offset: ?>>
        %20 = arith.muli %13, %10 : i64
        %21 = arith.index_cast %20 : i64 to index
        scf.for %arg20 = %c0_i32 to %18 step %c1024_i32  : i32 {
          %32 = arith.index_cast %arg20 : i32 to index
          %33 = arith.addi %21, %32 : index
          %c1023 = arith.constant 1023 : index
          %34 = arith.addi %33, %c1023 : index
          %c1_6 = arith.constant 1 : index
          %35 = arith.addi %34, %c1_6 : index
          %c0_7 = arith.constant 0 : index
          %36 = arith.maxsi %c0_7, %35 : index
          %37 = hivm.hir.pointer_cast(%19) [%36] : memref<?xi32>
          annotation.mark %37 {address_space = #hivm.address_space<gm>} : memref<?xi32>
          %reinterpret_cast_8 = memref.reinterpret_cast %37 to offset: [%33], sizes: [1024], strides: [1] : memref<?xi32> to memref<1024xi32, strided<[1], offset: ?>>
          %alloc = memref.alloc() : memref<1024xi32>
          %38 = arith.addi %32, %c1024 : index
          %39 = arith.index_cast %18 : i32 to index
          %40 = arith.maxsi %32, %39 : index
          %41 = arith.minsi %38, %40 : index
          %42 = arith.subi %41, %32 : index
          %43 = arith.cmpi slt, %42, %c1024 : index
          scf.if %43 {
            linalg.fill ins(%c0_i32 : i32) outs(%alloc : memref<1024xi32>)
          } {hivm.unlikely_condition}
          %subview = memref.subview %reinterpret_cast_8[0] [%42] [1] : memref<1024xi32, strided<[1], offset: ?>> to memref<?xi32, strided<[1], offset: ?>>
          %subview_9 = memref.subview %alloc[0] [%42] [1] : memref<1024xi32> to memref<?xi32, strided<[1]>>
          memref.copy %subview, %subview_9 : memref<?xi32, strided<[1], offset: ?>> to memref<?xi32, strided<[1]>>
          %44 = bufferization.to_tensor %alloc restrict writable : memref<1024xi32>
          %c1023_10 = arith.constant 1023 : index
          %45 = arith.addi %32, %c1023_10 : index
          %c1_11 = arith.constant 1 : index
          %46 = arith.addi %45, %c1_11 : index
          %c0_12 = arith.constant 0 : index
          %47 = arith.maxsi %c0_12, %46 : index
          %48 = hivm.hir.pointer_cast(%11) [%47] : memref<?xi32>
          annotation.mark %48 {address_space = #hivm.address_space<gm>} : memref<?xi32>
          %reinterpret_cast_13 = memref.reinterpret_cast %48 to offset: [%32], sizes: [1024], strides: [1] : memref<?xi32> to memref<1024xi32, strided<[1], offset: ?>>
          %extracted_slice_14 = tensor.extract_slice %44[0] [%42] [1] : tensor<1024xi32> to tensor<?xi32>
          %subview_15 = memref.subview %reinterpret_cast_13[0] [%42] [1] : memref<1024xi32, strided<[1], offset: ?>> to memref<?xi32, strided<[1], offset: ?>>
          bufferization.materialize_in_destination %extracted_slice_14 in writable %subview_15 : (tensor<?xi32>, memref<?xi32, strided<[1], offset: ?>>) -> ()
        }
        %reinterpret_cast_3 = memref.reinterpret_cast %arg3 to offset: [1], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1], offset: 1>>
        %22 = memref.load %reinterpret_cast_3[%c0] : memref<1xi32, strided<[1], offset: 1>>
        %23 = arith.cmpi eq, %22, %c1_i32 : i32
        %reinterpret_cast_4 = memref.reinterpret_cast %arg11 to offset: [%9], sizes: [1], strides: [1] : memref<?xi8> to memref<1xi8, strided<[1], offset: ?>>
        %24 = memref.load %reinterpret_cast_4[%c0] {was_bool_to_int8 = true} : memref<1xi8, strided<[1], offset: ?>>
        %25 = arith.extui %23 : i1 to i8
        %26 = arith.andi %25, %24 : i8
        %27 = arith.cmpi ne, %26, %c0_i8 : i8
        %28 = scf.if %27 -> (i32) {
          %reinterpret_cast_6 = memref.reinterpret_cast %arg10 to offset: [%9], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1], offset: ?>>
          %32 = memref.load %reinterpret_cast_6[%c0] : memref<1xi32, strided<[1], offset: ?>>
          %33 = memref.load %arg4[%c0] : memref<?xi64>
          %34 = arith.trunci %33 : i64 to i32
          %35 = arith.divsi %34, %32 : i32
          %36 = arith.extsi %35 : i32 to i64
          %37 = arith.cmpi slt, %36, %10 : i64
          %38 = arith.index_cast %35 : i32 to index
          %39 = arith.addi %21, %38 : index
          %c1_7 = arith.constant 1 : index
          %40 = arith.index_cast %39 : index to i64
          %c4_i64 = arith.constant 4 : i64
          %41 = arith.muli %40, %c4_i64 : i64
          %42 = arith.addi %19, %41 : i64
          %43 = hivm.hir.pointer_cast(%42) [%c1_7] : memref<?xi32>
          annotation.mark %43 {address_space = #hivm.address_space<gm>} : memref<?xi32>
          %reinterpret_cast_8 = memref.reinterpret_cast %43 to offset: [0], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1]>>
          %44 = scf.if %37 -> (i32) {
            %51 = memref.load %reinterpret_cast_8[%c0] : memref<1xi32, strided<[1]>>
            scf.yield %51 : i32
          } else {
            scf.yield %c0_i32 : i32
          }
          %45 = arith.sitofp %44 : i32 to f32
          %46 = arith.fptosi %45 : f32 to i32
          %47 = arith.muli %46, %32 : i32
          %48 = arith.muli %35, %32 : i32
          %49 = arith.subi %34, %48 : i32
          %50 = arith.addi %47, %49 : i32
          scf.yield %50 : i32
        } else {
          scf.yield %c-1_i32 : i32
        }
        %29 = arith.muli %arg17, %arg13 : i32
        %30 = arith.index_cast %29 : i32 to index
        %reinterpret_cast_5 = memref.reinterpret_cast %arg12 to offset: [%30], sizes: [512], strides: [1] : memref<?xi32> to memref<512xi32, strided<[1], offset: ?>>
        %31 = linalg.fill ins(%28 : i32) outs(%3 : tensor<512xi32>) -> tensor<512xi32>
        %extracted_slice = tensor.extract_slice %31[0] [1] [1] : tensor<512xi32> to tensor<1xi32>
        %inserted_slice = tensor.insert_slice %extracted_slice into %4[0] [1] [1] : tensor<1xi32> into tensor<512xi32>
        bufferization.materialize_in_destination %inserted_slice in writable %reinterpret_cast_5 : (tensor<512xi32>, memref<512xi32, strided<[1], offset: ?>>) -> ()
      }
    }
    return
  }
}
