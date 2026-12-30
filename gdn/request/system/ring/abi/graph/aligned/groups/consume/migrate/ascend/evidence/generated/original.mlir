module attributes {hacc.target = #hacc.target<"Ascend910B2">} {
  func.func @precopy_mamba_align_fused_kernel(%arg0: memref<?xi8>, %arg1: memref<?xi8>, %arg2: memref<?xi32> {tt.tensor_kind = 0 : i32}, %arg3: memref<?xi32> {tt.tensor_kind = 0 : i32}, %arg4: memref<?xi32> {tt.tensor_kind = 0 : i32}, %arg5: memref<?xi64> {tt.tensor_kind = 0 : i32}, %arg6: i64, %arg7: memref<?xi64> {tt.tensor_kind = 2 : i32}, %arg8: memref<?xi64> {tt.tensor_kind = 0 : i32}, %arg9: memref<?xi32> {tt.tensor_kind = 0 : i32}, %arg10: memref<?xi64> {tt.tensor_kind = 0 : i32}, %arg11: memref<?xi32> {tt.tensor_kind = 0 : i32}, %arg12: memref<?xi32> {tt.tensor_kind = 0 : i32}, %arg13: memref<?xi32>, %arg14: memref<?xi64>, %arg15: memref<?xi64> {tt.tensor_kind = 0 : i32}, %arg16: i32, %arg17: i32, %arg18: i32, %arg19: i32, %arg20: i32, %arg21: i32) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, global_kernel = "local", mix_mode = "aiv", parallel_mode = "simd"} {
    %c8 = arith.constant 8 : index
    %c0_i8 = arith.constant 0 : i8
    %c1024 = arith.constant 1024 : index
    %c1 = arith.constant 1 : index
    %c0 = arith.constant 0 : index
    %c1_i32 = arith.constant 1 : i32
    %c0_i32 = arith.constant 0 : i32
    %c0_i64 = arith.constant 0 : i64
    %c1024_i64 = arith.constant 1024 : i64
    %c8_i64 = arith.constant 8 : i64
    %0 = arith.cmpi sge, %arg19, %c1_i32 : i32
    scf.if %0 {
    } else {
      %1 = arith.index_cast %arg19 : i32 to index
      %reinterpret_cast = memref.reinterpret_cast %arg15 to offset: [%1], sizes: [1], strides: [1] : memref<?xi64> to memref<1xi64, strided<[1], offset: ?>>
      %2 = memref.load %reinterpret_cast[%c0] : memref<1xi64, strided<[1], offset: ?>>
      %3 = arith.cmpi slt, %2, %c0_i64 : i64
      scf.if %3 {
      } else {
        %4 = arith.index_cast %2 : i64 to index
        %reinterpret_cast_0 = memref.reinterpret_cast %arg3 to offset: [%4], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1], offset: ?>>
        %5 = memref.load %reinterpret_cast_0[%c0] : memref<1xi32, strided<[1], offset: ?>>
        %reinterpret_cast_1 = memref.reinterpret_cast %arg2 to offset: [%4], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1], offset: ?>>
        %6 = memref.load %reinterpret_cast_1[%c0] : memref<1xi32, strided<[1], offset: ?>>
        %7 = arith.cmpi slt, %5, %c0_i32 : i32
        %8 = arith.cmpi eq, %5, %6 : i32
        %9 = arith.ori %7, %8 : i1
        scf.if %9 {
        } else {
          %reinterpret_cast_2 = memref.reinterpret_cast %arg4 to offset: [%4], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1], offset: ?>>
          %10 = memref.load %reinterpret_cast_2[%c0] : memref<1xi32, strided<[1], offset: ?>>
          %11 = arith.index_cast %arg20 : i32 to index
          %reinterpret_cast_3 = memref.reinterpret_cast %arg7 to offset: [%11], sizes: [1], strides: [1] : memref<?xi64> to memref<1xi64, strided<[1], offset: ?>>
          %12 = memref.load %reinterpret_cast_3[%c0] : memref<1xi64, strided<[1], offset: ?>>
          %reinterpret_cast_4 = memref.reinterpret_cast %arg8 to offset: [%11], sizes: [1], strides: [1] : memref<?xi64> to memref<1xi64, strided<[1], offset: ?>>
          %13 = memref.load %reinterpret_cast_4[%c0] : memref<1xi64, strided<[1], offset: ?>>
          %reinterpret_cast_5 = memref.reinterpret_cast %arg9 to offset: [%11], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1], offset: ?>>
          %14 = memref.load %reinterpret_cast_5[%c0] : memref<1xi32, strided<[1], offset: ?>>
          %reinterpret_cast_6 = memref.reinterpret_cast %arg10 to offset: [%11], sizes: [1], strides: [1] : memref<?xi64> to memref<1xi64, strided<[1], offset: ?>>
          %15 = memref.load %reinterpret_cast_6[%c0] : memref<1xi64, strided<[1], offset: ?>>
          %reinterpret_cast_7 = memref.reinterpret_cast %arg11 to offset: [%11], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1], offset: ?>>
          %16 = memref.load %reinterpret_cast_7[%c0] : memref<1xi32, strided<[1], offset: ?>>
          %reinterpret_cast_8 = memref.reinterpret_cast %arg12 to offset: [%11], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1], offset: ?>>
          %17 = memref.load %reinterpret_cast_8[%c0] : memref<1xi32, strided<[1], offset: ?>>
          %18 = arith.index_cast %17 : i32 to index
          %reinterpret_cast_9 = memref.reinterpret_cast %arg5 to offset: [%18], sizes: [1], strides: [1] : memref<?xi64> to memref<1xi64, strided<[1], offset: ?>>
          %19 = memref.load %reinterpret_cast_9[%c0] : memref<1xi64, strided<[1], offset: ?>>
          %20 = arith.muli %2, %arg6 : i64
          %21 = arith.index_cast %20 : i64 to index
          %22 = arith.index_cast %6 : i32 to index
          %23 = arith.addi %21, %22 : index
          %c1_10 = arith.constant 1 : index
          %24 = arith.index_cast %23 : index to i64
          %c4_i64 = arith.constant 4 : i64
          %25 = arith.muli %24, %c4_i64 : i64
          %26 = arith.addi %19, %25 : i64
          %27 = hivm.hir.pointer_cast(%26) [%c1_10] : memref<?xi32>
          annotation.mark %27 {address_space = #hivm.address_space<gm>} : memref<?xi32>
          %reinterpret_cast_11 = memref.reinterpret_cast %27 to offset: [0], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1]>>
          %28 = memref.load %reinterpret_cast_11[%c0] : memref<1xi32, strided<[1]>>
          %29 = arith.extsi %28 : i32 to i64
          %30 = arith.muli %29, %13 : i64
          %31 = arith.addi %12, %30 : i64
          %32 = arith.cmpi sgt, %16, %c0_i32 : i32
          scf.if %32 {
            %33 = arith.cmpi sgt, %arg21, %c0_i32 : i32
            scf.if %33 {
            } else {
              %34 = arith.index_cast %5 : i32 to index
              %35 = arith.addi %21, %34 : index
              %c1_12 = arith.constant 1 : index
              %36 = arith.index_cast %35 : index to i64
              %c4_i64_13 = arith.constant 4 : i64
              %37 = arith.muli %36, %c4_i64_13 : i64
              %38 = arith.addi %19, %37 : i64
              %39 = hivm.hir.pointer_cast(%38) [%c1_12] : memref<?xi32>
              annotation.mark %39 {address_space = #hivm.address_space<gm>} : memref<?xi32>
              %reinterpret_cast_14 = memref.reinterpret_cast %39 to offset: [0], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1]>>
              %40 = memref.load %reinterpret_cast_14[%c0] : memref<1xi32, strided<[1]>>
              %41 = arith.extsi %40 : i32 to i64
              %42 = arith.extsi %10 : i32 to i64
              %43 = arith.muli %42, %15 : i64
              %44 = arith.extsi %14 : i32 to i64
              %45 = arith.muli %43, %44 : i64
              %46 = arith.muli %41, %13 : i64
              %47 = arith.addi %12, %46 : i64
              %48 = arith.addi %47, %45 : i64
              %49 = arith.subi %16, %10 : i32
              %50 = arith.extsi %49 : i32 to i64
              %51 = arith.muli %50, %15 : i64
              %52 = arith.muli %51, %44 : i64
              scf.for %arg22 = %c0_i64 to %52 step %c1024_i64  : i64 {
                %53 = arith.index_cast %arg22 : i64 to index
                %c1023 = arith.constant 1023 : index
                %54 = arith.addi %53, %c1023 : index
                %c1_15 = arith.constant 1 : index
                %55 = arith.addi %54, %c1_15 : index
                %c0_16 = arith.constant 0 : index
                %56 = arith.maxsi %c0_16, %55 : index
                %57 = hivm.hir.pointer_cast(%48) [%56] : memref<?xi8>
                annotation.mark %57 {address_space = #hivm.address_space<gm>} : memref<?xi8>
                %reinterpret_cast_17 = memref.reinterpret_cast %57 to offset: [%53], sizes: [1024], strides: [1] : memref<?xi8> to memref<1024xi8, strided<[1], offset: ?>>
                %alloc = memref.alloc() : memref<1024xi8>
                %58 = arith.addi %53, %c1024 : index
                %59 = arith.index_cast %52 : i64 to index
                %60 = arith.maxsi %53, %59 : index
                %61 = arith.minsi %58, %60 : index
                %62 = arith.subi %61, %53 : index
                %63 = arith.cmpi slt, %62, %c1024 : index
                scf.if %63 {
                  linalg.fill ins(%c0_i8 : i8) outs(%alloc : memref<1024xi8>)
                } {hivm.unlikely_condition}
                %subview = memref.subview %reinterpret_cast_17[0] [%62] [1] : memref<1024xi8, strided<[1], offset: ?>> to memref<?xi8, strided<[1], offset: ?>>
                %subview_18 = memref.subview %alloc[0] [%62] [1] : memref<1024xi8> to memref<?xi8, strided<[1]>>
                memref.copy %subview, %subview_18 : memref<?xi8, strided<[1], offset: ?>> to memref<?xi8, strided<[1]>>
                %64 = bufferization.to_tensor %alloc restrict writable : memref<1024xi8>
                %c1023_19 = arith.constant 1023 : index
                %65 = arith.addi %53, %c1023_19 : index
                %c1_20 = arith.constant 1 : index
                %66 = arith.addi %65, %c1_20 : index
                %c0_21 = arith.constant 0 : index
                %67 = arith.maxsi %c0_21, %66 : index
                %68 = hivm.hir.pointer_cast(%31) [%67] : memref<?xi8>
                annotation.mark %68 {address_space = #hivm.address_space<gm>} : memref<?xi8>
                %reinterpret_cast_22 = memref.reinterpret_cast %68 to offset: [%53], sizes: [1024], strides: [1] : memref<?xi8> to memref<1024xi8, strided<[1], offset: ?>>
                %extracted_slice = tensor.extract_slice %64[0] [%62] [1] : tensor<1024xi8> to tensor<?xi8>
                %subview_23 = memref.subview %reinterpret_cast_22[0] [%62] [1] : memref<1024xi8, strided<[1], offset: ?>> to memref<?xi8, strided<[1], offset: ?>>
                bufferization.materialize_in_destination %extracted_slice in writable %subview_23 : (tensor<?xi8>, memref<?xi8, strided<[1], offset: ?>>) -> ()
              }
            }
          } else {
            %33 = arith.index_cast %5 : i32 to index
            %34 = arith.addi %21, %33 : index
            %35 = arith.index_cast %10 : i32 to index
            %36 = arith.addi %34, %35 : index
            %c1_12 = arith.constant 1 : index
            %37 = arith.index_cast %36 : index to i64
            %c4_i64_13 = arith.constant 4 : i64
            %38 = arith.muli %37, %c4_i64_13 : i64
            %39 = arith.addi %19, %38 : i64
            %40 = hivm.hir.pointer_cast(%39) [%c1_12] : memref<?xi32>
            annotation.mark %40 {address_space = #hivm.address_space<gm>} : memref<?xi32>
            %reinterpret_cast_14 = memref.reinterpret_cast %40 to offset: [0], sizes: [1], strides: [1] : memref<?xi32> to memref<1xi32, strided<[1]>>
            %41 = memref.load %reinterpret_cast_14[%c0] : memref<1xi32, strided<[1]>>
            %42 = arith.extsi %41 : i32 to i64
            %43 = arith.muli %42, %13 : i64
            %44 = arith.addi %12, %43 : i64
            %45 = arith.extsi %14 : i32 to i64
            %46 = arith.muli %15, %45 : i64
            %47 = arith.divsi %46, %c8_i64 : i64
            %48 = arith.extsi %arg21 : i32 to i64
            %49 = arith.muli %48, %47 : i64
            %50 = arith.addi %49, %47 : i64
            %51 = arith.minsi %50, %47 : i64
            scf.for %arg22 = %49 to %51 step %c1024_i64  : i64 {
              %53 = arith.index_cast %arg22 : i64 to index
              %c1023 = arith.constant 1023 : index
              %54 = arith.addi %53, %c1023 : index
              %c1_15 = arith.constant 1 : index
              %55 = arith.addi %54, %c1_15 : index
              %c0_16 = arith.constant 0 : index
              %56 = arith.maxsi %c0_16, %55 : index
              %57 = hivm.hir.pointer_cast(%44) [%56] : memref<?xi64>
              annotation.mark %57 {address_space = #hivm.address_space<gm>} : memref<?xi64>
              %reinterpret_cast_17 = memref.reinterpret_cast %57 to offset: [%53], sizes: [1024], strides: [1] : memref<?xi64> to memref<1024xi64, strided<[1], offset: ?>>
              %alloc = memref.alloc() : memref<1024xi64>
              %58 = arith.addi %53, %c1024 : index
              %59 = arith.index_cast %51 : i64 to index
              %60 = arith.maxsi %53, %59 : index
              %61 = arith.minsi %58, %60 : index
              %62 = arith.subi %61, %53 : index
              %63 = arith.cmpi slt, %62, %c1024 : index
              scf.if %63 {
                linalg.fill ins(%c0_i64 : i64) outs(%alloc : memref<1024xi64>)
              } {hivm.unlikely_condition}
              %subview = memref.subview %reinterpret_cast_17[0] [%62] [1] : memref<1024xi64, strided<[1], offset: ?>> to memref<?xi64, strided<[1], offset: ?>>
              %subview_18 = memref.subview %alloc[0] [%62] [1] : memref<1024xi64> to memref<?xi64, strided<[1]>>
              memref.copy %subview, %subview_18 : memref<?xi64, strided<[1], offset: ?>> to memref<?xi64, strided<[1]>>
              %64 = bufferization.to_tensor %alloc restrict writable : memref<1024xi64>
              %c1023_19 = arith.constant 1023 : index
              %65 = arith.addi %53, %c1023_19 : index
              %c1_20 = arith.constant 1 : index
              %66 = arith.addi %65, %c1_20 : index
              %c0_21 = arith.constant 0 : index
              %67 = arith.maxsi %c0_21, %66 : index
              %68 = hivm.hir.pointer_cast(%31) [%67] : memref<?xi64>
              annotation.mark %68 {address_space = #hivm.address_space<gm>} : memref<?xi64>
              %reinterpret_cast_22 = memref.reinterpret_cast %68 to offset: [%53], sizes: [1024], strides: [1] : memref<?xi64> to memref<1024xi64, strided<[1], offset: ?>>
              %extracted_slice = tensor.extract_slice %64[0] [%62] [1] : tensor<1024xi64> to tensor<?xi64>
              %subview_23 = memref.subview %reinterpret_cast_22[0] [%62] [1] : memref<1024xi64, strided<[1], offset: ?>> to memref<?xi64, strided<[1], offset: ?>>
              bufferization.materialize_in_destination %extracted_slice in writable %subview_23 : (tensor<?xi64>, memref<?xi64, strided<[1], offset: ?>>) -> ()
            }
            %52 = arith.cmpi eq, %arg21, %c0_i32 : i32
            scf.if %52 {
              %53 = arith.muli %47, %c8_i64 : i64
              %54 = arith.subi %46, %53 : i64
              %55 = arith.addi %44, %53 : i64
              %56 = arith.addi %31, %53 : i64
              %c8_15 = arith.constant 8 : index
              %57 = hivm.hir.pointer_cast(%55) [%c8_15] : memref<?xi8>
              annotation.mark %57 {address_space = #hivm.address_space<gm>} : memref<?xi8>
              %reinterpret_cast_16 = memref.reinterpret_cast %57 to offset: [0], sizes: [8], strides: [1] : memref<?xi8> to memref<8xi8, strided<[1]>>
              %alloc = memref.alloc() : memref<8xi8>
              %58 = arith.index_cast %54 : i64 to index
              %59 = arith.maxsi %58, %c0 : index
              %60 = arith.minsi %59, %c8 : index
              %61 = arith.cmpi slt, %60, %c8 : index
              scf.if %61 {
                linalg.fill ins(%c0_i8 : i8) outs(%alloc : memref<8xi8>)
              } {hivm.unlikely_condition}
              %subview = memref.subview %reinterpret_cast_16[0] [%60] [1] : memref<8xi8, strided<[1]>> to memref<?xi8, strided<[1]>>
              %subview_17 = memref.subview %alloc[0] [%60] [1] : memref<8xi8> to memref<?xi8, strided<[1]>>
              memref.copy %subview, %subview_17 : memref<?xi8, strided<[1]>> to memref<?xi8, strided<[1]>>
              %62 = bufferization.to_tensor %alloc restrict writable : memref<8xi8>
              %c8_18 = arith.constant 8 : index
              %63 = hivm.hir.pointer_cast(%56) [%c8_18] : memref<?xi8>
              annotation.mark %63 {address_space = #hivm.address_space<gm>} : memref<?xi8>
              %reinterpret_cast_19 = memref.reinterpret_cast %63 to offset: [0], sizes: [8], strides: [1] : memref<?xi8> to memref<8xi8, strided<[1]>>
              %extracted_slice = tensor.extract_slice %62[0] [%60] [1] : tensor<8xi8> to tensor<?xi8>
              %subview_20 = memref.subview %reinterpret_cast_19[0] [%60] [1] : memref<8xi8, strided<[1]>> to memref<?xi8, strided<[1]>>
              bufferization.materialize_in_destination %extracted_slice in writable %subview_20 : (tensor<?xi8>, memref<?xi8, strided<[1]>>) -> ()
            }
          }
        }
      }
    }
    return
  }
}
