// High-level picture
// ------------------
// The host gives this kernel a 258x258 input: the 256x256 image plus a
// replicated 1-pixel border.  The output is the original 256x256 size.
//
// A 16x16x1 launch grid runs 256 tile blocks.  Each block computes one
// 16x16 output region, so 16 blocks * 16 pixels = 256 pixels per dimension.
// Every output pixel is the weighted sum of this 3x3 neighbourhood:
//
//     1/16  2/16  1/16
//     2/16  4/16  2/16
//     1/16  2/16  1/16
//
// A value such as tile<16x16xf32> holds 256 f32 values operated on together.
// The elementwise arithmetic below therefore computes 256 pixels per block.
//
// cuda_tile.module is the Tile IR compilation unit containing the kernel.

cuda_tile.module @gaussian_blur {
  // entry declares a GPU kernel callable by the host.  Each tile<ptr<f32>>
  // is a scalar Tile IR value holding a typed global-memory pointer.  The
  // pointers gain their array shapes through make_tensor_view below.
  entry @gauss_256x256(
      %in: tile<ptr<f32>>,
      %out: tile<ptr<f32>>) {
    // make_tensor_view does not allocate or copy.  It describes the flat input
    // allocation as a row-major 258x258 array.  Moving down one row advances
    // 258 f32 values; moving right advances one.  The extra rows and columns
    // contain the replicate border created by run_gaussian.py.
    %in_tensor = make_tensor_view %in, shape = [258, 258], strides = [258, 1]
        : tensor_view<258x258xf32, strides=[258,1]>
    // Describe the output pointer as a row-major 256x256 array.  This is also
    // metadata over host-provided memory, rather than a new allocation.
    %out_tensor = make_tensor_view %out, shape = [256, 256], strides = [256, 1]
        : tensor_view<256x256xf32, strides=[256,1]>

    // A strided view exposes addressable 16x16 input windows.
    // traversal_strides=[1,1] means that increasing a view index by one moves
    // the window by one pixel.  Adjacent windows overlap by 15 pixels; that
    // overlap lets us obtain the nine shifted neighbourhood tiles.
    %in_view = make_strided_view %in_tensor
        : strided_view<tile=(16x16), traversal_strides=[1,1], tensor_view<258x258xf32, strides=[258,1]>>
    // A partition view divides the output into non-overlapping 16x16 regions.
    // Output view index [m,n] begins at pixel [16*m,16*n].  By contrast, the
    // strided input view index [m,n] begins directly at input pixel [m,n].
    %out_view = make_partition_view %out_tensor
        : partition_view<tile=(16x16), tensor_view<256x256xf32, strides=[256,1]>>

    // Read this block coordinate in the 3-D launch grid.  We use X as the tile
    // row (%pid_m), Y as the tile column (%pid_n), and Z is 0 for this grid.
    %pid_m, %pid_n, %pid_z = get_tile_block_id : tile<i32>
    // The output view index space is 16x16.  These queried sizes are unused by
    // the fixed-size kernel, but show that valid M and N block IDs are [0,16).
    %m_dim_size, %n_dim_size = get_index_space_shape %out_view
        : partition_view<tile=(16x16), tensor_view<256x256xf32, strides=[256,1]>> -> tile<i32>

    // Convert output-tile coordinates to input pixel coordinates.  muli and
    // addi mean integer multiply and add.  tile<i32> with no dimensions is a
    // scalar integer value.
    //
    // Example: for %pid_m=3, %m0=3*16=48.  The windows at rows 48, 49,
    // and 50 provide the upper, centre, and lower neighbours for this block.
    // The original image starts at coordinate 1 in the padded input, which is
    // why offsets 0, 1, and 2 represent neighbours -1, 0, and +1.
    %c16 = constant <i32:16> : tile<i32>
    %c1 = constant <i32:1> : tile<i32>
    %c2 = constant <i32:2> : tile<i32>
    // Pixel origin of the top/left neighbourhood window for this block.
    %m0 = muli %pid_m, %c16 : tile<i32>
    %n0 = muli %pid_n, %c16 : tile<i32>
    // Origins shifted by one and two pixels for the other filter positions.
    %m1 = addi %m0, %c1 : tile<i32>
    %m2 = addi %m0, %c2 : tile<i32>
    %n1 = addi %n0, %c1 : tile<i32>
    %n2 = addi %n0, %c2 : tile<i32>

    // Construct nine 16x16 coefficient tiles for the Gaussian matrix.
    // Putting a scalar literal in tile<16x16xf32> splats it to all 256 lanes.
    // The nine coefficients sum to 1, preserving a constant image brightness.
    %w00 = constant <f32:0.0625> : tile<16x16xf32>
    %w01 = constant <f32:0.125>  : tile<16x16xf32>
    %w02 = constant <f32:0.0625> : tile<16x16xf32>
    %w10 = constant <f32:0.125>  : tile<16x16xf32>
    %w11 = constant <f32:0.25>   : tile<16x16xf32>
    %w12 = constant <f32:0.125>  : tile<16x16xf32>
    %w20 = constant <f32:0.0625> : tile<16x16xf32>
    %w21 = constant <f32:0.125>  : tile<16x16xf32>
    %w22 = constant <f32:0.0625> : tile<16x16xf32>


    // Load nine overlapping 16x16 input tiles.  At any lane [i,j]:
    //
    //     t00[i,j]  t01[i,j]  t02[i,j]
    //     t10[i,j]  t11[i,j]  t12[i,j]
    //     t20[i,j]  t21[i,j]  t22[i,j]
    //
    // are the nine source pixels used for output lane [i,j].  The replicated
    // border makes these loads valid for the first and last output pixels.
    //
    // load_view_tko is a token-ordered global-memory load.  It returns data
    // plus an abstract ordering token.  weak means the locations are not
    // concurrently modified; it does NOT mean clamped or padded.  These nine
    // independent reads do not need token chains between them.  The annotation
    // after the colon lists the operand types, then the result types.
    //
    // Top row of the 3x3 neighbourhood.
    %t00, %tok00 = load_view_tko weak %in_view[%m0, %n0]
        : strided_view<tile=(16x16), traversal_strides=[1,1], tensor_view<258x258xf32, strides=[258,1]>>,
          tile<i32> -> tile<16x16xf32>, token
    %t01, %tok01 = load_view_tko weak %in_view[%m0, %n1]
        : strided_view<tile=(16x16), traversal_strides=[1,1], tensor_view<258x258xf32, strides=[258,1]>>,
          tile<i32> -> tile<16x16xf32>, token
    %t02, %tok02 = load_view_tko weak %in_view[%m0, %n2]
        : strided_view<tile=(16x16), traversal_strides=[1,1], tensor_view<258x258xf32, strides=[258,1]>>,
          tile<i32> -> tile<16x16xf32>, token

    // Middle row; t11 supplies the centre pixel for every output lane.
    %t10, %tok10 = load_view_tko weak %in_view[%m1, %n0]
        : strided_view<tile=(16x16), traversal_strides=[1,1], tensor_view<258x258xf32, strides=[258,1]>>,
          tile<i32> -> tile<16x16xf32>, token
    %t11, %tok11 = load_view_tko weak %in_view[%m1, %n1]
        : strided_view<tile=(16x16), traversal_strides=[1,1], tensor_view<258x258xf32, strides=[258,1]>>,
          tile<i32> -> tile<16x16xf32>, token
    %t12, %tok12 = load_view_tko weak %in_view[%m1, %n2]
        : strided_view<tile=(16x16), traversal_strides=[1,1], tensor_view<258x258xf32, strides=[258,1]>>,
          tile<i32> -> tile<16x16xf32>, token

    // Bottom row of the 3x3 neighbourhood.
    %t20, %tok20 = load_view_tko weak %in_view[%m2, %n0]
        : strided_view<tile=(16x16), traversal_strides=[1,1], tensor_view<258x258xf32, strides=[258,1]>>,
          tile<i32> -> tile<16x16xf32>, token
    %t21, %tok21 = load_view_tko weak %in_view[%m2, %n1]
        : strided_view<tile=(16x16), traversal_strides=[1,1], tensor_view<258x258xf32, strides=[258,1]>>,
          tile<i32> -> tile<16x16xf32>, token
    %t22, %tok22 = load_view_tko weak %in_view[%m2, %n2]
        : strided_view<tile=(16x16), traversal_strides=[1,1], tensor_view<258x258xf32, strides=[258,1]>>,
          tile<i32> -> tile<16x16xf32>, token

    // Apply the filter with elementwise floating-point operations.  mulf
    // multiplies matching tile elements and addf adds matching elements.  The
    // f distinguishes them from integer muli/addi.  This is not matrix
    // multiplication and does not mix lanes: every lane independently sums
    // its own nine weighted pixels.
    //
    // Tile IR uses SSA form, so each acc value is a new immutable intermediate.
    //
    // Start with weighted top row: t00*w00 + t01*w01 + t02*w02.
    %acc0 = mulf %t00, %w00 : tile<16x16xf32>
    %acc1 = mulf %t01, %w01 : tile<16x16xf32>
    %acc2 = addf %acc0, %acc1 : tile<16x16xf32>
    %acc3 = mulf %t02, %w02 : tile<16x16xf32>
    %acc4 = addf %acc2, %acc3 : tile<16x16xf32>

    // Add the weighted middle row to the running total.
    %acc5 = mulf %t10, %w10 : tile<16x16xf32>
    %acc6 = addf %acc4, %acc5 : tile<16x16xf32>
    %acc7 = mulf %t11, %w11 : tile<16x16xf32>
    %acc8 = addf %acc6, %acc7 : tile<16x16xf32>
    %acc9 = mulf %t12, %w12 : tile<16x16xf32>
    %acc10 = addf %acc8, %acc9 : tile<16x16xf32>

    // Add the weighted bottom row; result will hold 256 blurred pixels.
    %acc11 = mulf %t20, %w20 : tile<16x16xf32>
    %acc12 = addf %acc10, %acc11 : tile<16x16xf32>
    %acc13 = mulf %t21, %w21 : tile<16x16xf32>
    %acc14 = addf %acc12, %acc13 : tile<16x16xf32>
    %acc15 = mulf %t22, %w22 : tile<16x16xf32>
    %result = addf %acc14, %acc15 : tile<16x16xf32>

    // Write this block result to output partition [pid_m,pid_n].  Partition
    // tiles never overlap, so every block writes a distinct 16x16 region.  The
    // returned ordering token is unused because this is the final memory action.
    %store_tok = store_view_tko weak %result, %out_view[%pid_m, %pid_n]
        : tile<16x16xf32>,
          partition_view<tile=(16x16), tensor_view<256x256xf32, strides=[256,1]>>,
          tile<i32> -> token
  }
}
