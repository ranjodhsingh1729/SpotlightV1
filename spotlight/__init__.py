# import os

# # This addresses issues where too many processes/threads are observed.
# # Limit threads to avoid excessive process spawning (especially from numpy/BLAS)
# os.environ["OMP_NUM_THREADS"] = "1"
# os.environ["OPENBLAS_NUM_THREADS"] = "1"
# os.environ["MKL_NUM_THREADS"] = "1"
# os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
# os.environ["NUMEXPR_NUM_THREADS"] = "1"

# try:
#     import cv2
#     cv2.setNumThreads(0)
# except ImportError:
#     pass
