#############################
#    Seishun Buta Yarou     #   
#      S02 filtering        #  
#       JPBD source         #  
#     by Sergio00166        #
#############################
# Use FGS at 10
from vstools import initialize_clip, finalize_clip
from functions import bm3d_luma, NERSSAA
from vsdenoise import nl_means, bm3d
from vssource import BestSource
import vapoursynth as vs
from os import cpu_count

core = vs.core
core.num_threads = cpu_count() // 2
src = BestSource.source("__SRC__")
src = initialize_clip(src)

filtered = NERSSAA(src, sharpness=0.75)
denoise = bm3d_luma(filtered, sigma=2, tr=2, profile=bm3d.Profile.FAST)
denoise = nl_means(denoise, h=0.3, tr=2, planes=[1, 2])
deband = core.placebo.Deband(denoise, planes=1, threshold=1, grain=1)
finalize_clip(deband).set_output()

 
