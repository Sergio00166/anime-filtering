#############################
#   Cyberpunk Edgerunners   #   
#    Season 2 filtering     #  
#   Netflix 4K SDR source   #  
#     by Sergio00166        #
#############################
# Use FGS at 18
from vstools import initialize_clip, finalize_clip
from vskernels import Catrom, Hermite, BSpline
from vsdehalo.mask import fine_dehalo
from vsdenoise import deblock as dbk
from vssource import BestSource
import vapoursynth as vs
from os import cpu_count

core = vs.core
core.num_threads = cpu_count() // 2
src = BestSource.source("__SRC__")
src = initialize_clip(src)

# Split planes and deblock luma
y,u,v = core.std.SplitPlanes(src)
deblock = dbk.deblock_qed(y, beta=(8,8))

# Downscale to 1080p YUV 4:2:0
new_u = Catrom (linear=True).scale(u,       width=960,  height=540)
new_v = Catrom (linear=True).scale(v,       width=960,  height=540)
new_y = Hermite(linear=True).scale(deblock, width=1920, height=1080)
blur  = BSpline(linear=True).scale(deblock, width=1920, height=1080)

# Delowpass it, and dehalo
diff = core.std.MakeDiff(new_y, blur)
delowpass = core.std.MergeDiff(new_y, diff)
deh = fine_dehalo(delowpass, ss=1, planes=0)

# Merge and finalize
yuv = core.std.ShufflePlanes(
    [deh, new_u, new_v],
    planes=[0, 0, 0],
    colorfamily=vs.YUV
)
finalize_clip(yuv).set_output()

 