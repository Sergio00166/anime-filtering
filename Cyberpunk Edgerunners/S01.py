#############################
#   Cyberpunk Edgerunners   #   
#      S01 filtering        #  
#       JPBD source         #  
#     by Sergio00166        #
#############################
# Use FGS at 15
from vstools import initialize_clip, finalize_clip
from functions import bm3d_luma, NERSSAA
from vsdehalo.mask import fine_dehalo
from vsdenoise import nl_means, bm3d
from vssource import BestSource
import vapoursynth as vs
from os import cpu_count

core = vs.core
core.num_threads = cpu_count() // 2
src = BestSource.source("__SRC__")
src = initialize_clip(src) 

filtered = NERSSAA(src, sharpness=0.75)
deh = fine_dehalo(filtered, ss=1, planes=0)
denoise = bm3d_luma(deh, sigma=4, tr=2, profile=bm3d.Profile.FAST)
denoise = nl_means(denoise, h=0.4, tr=2, planes=[1, 2])
deband = core.placebo.Deband(denoise, planes=1, threshold=1, grain=1)
finalize_clip(deband).set_output()

 