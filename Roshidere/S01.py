#######################
#     Roshidere       #   
#     WEB source      #  
#   by Sergio00166    #
#######################
# Use FGS at 10
from vstools import initialize_clip, finalize_clip
from vsdehalo.mask import dehalo_alpha, fine_dehalo
from vssource import BestSource
from functions import NERSSAA
import vapoursynth as vs
from os import cpu_count

core = vs.core
core.num_threads = cpu_count() // 2
src = BestSource.source("__SRC__")
src = initialize_clip(src)
nnedi3 = NNEDI3(opencl=True, nns=3)

# The source has very strong haloing
filtered = NERSSAA(src, sharpness=0.5)
deh = fine_dehalo(filtered, ss=1, planes=0)
deband = core.placebo.Deband(deh, planes=1, threshold=1, grain=0)
finalize_clip(deband).set_output()

 