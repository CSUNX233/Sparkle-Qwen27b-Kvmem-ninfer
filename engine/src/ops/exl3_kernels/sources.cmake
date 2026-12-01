# Pure-CUDA EXL3 (mul1 QTIP Trellis) kernel static library manifest.
# Instantiates only cb=2 (mul1) for integer K=2..6 and half-integer h1(1.5)/h2(2.5)/h3(3.5).
target_sources(ninfer_exl3 PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/exl3_devctx.cu"
  "${CMAKE_CURRENT_LIST_DIR}/exl3_reconstruct.cu"
  "${CMAKE_CURRENT_LIST_DIR}/exl3_dispatch.cu"
  "${CMAKE_CURRENT_LIST_DIR}/inst/exl3_gemv_int8_k2_k3.cu"
  "${CMAKE_CURRENT_LIST_DIR}/inst/exl3_gemv_int8_k4.cu"
  "${CMAKE_CURRENT_LIST_DIR}/inst/exl3_gemv_int8_k5_k6.cu"
  "${CMAKE_CURRENT_LIST_DIR}/inst/exl3_gemv_int8_half.cu"
  "${CMAKE_CURRENT_LIST_DIR}/inst/exl3_gemv_int.cu"
  "${CMAKE_CURRENT_LIST_DIR}/inst/exl3_gemv_half.cu"
  "${CMAKE_CURRENT_LIST_DIR}/inst/exl3_gemm_k2_k3.cu"
  "${CMAKE_CURRENT_LIST_DIR}/inst/exl3_gemm_k4.cu"
  "${CMAKE_CURRENT_LIST_DIR}/inst/exl3_gemm_k5_k6.cu"
  "${CMAKE_CURRENT_LIST_DIR}/inst/exl3_gemm_half.cu"
)
