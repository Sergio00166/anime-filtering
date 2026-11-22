#############################
#      Solo Leveling        #   
#      S02 filtering        #  
#       JPBD source         #  
#     by Sergio00166        #
#############################
# Use FGS at 10
from vstools import initialize_clip, finalize_clip
from vsdehalo.mask import fine_dehalo
from vskernels import Hermite, Catrom
from vodesfunc import RescaleBuilder
from vsdenoise import nl_means, bm3d
from functions import bm3d_luma
from vssource import BestSource
from vsdenoise import nl_means
from vsscale import ArtCNN
import vapoursynth as vs
from os import cpu_count

core = vs.core
core.num_threads = cpu_count() // 2
src = BestSource.source("__SRC__")
src = initialize_clip(src)

_, rescale = (
    RescaleBuilder(src)
    .descale(Catrom(border_handling=2), 878*(16/9), 878)
    .double(ArtCNN.R8F64)
    .errormask(mask=0.0275, expand=2)
    .linemask() # Default is good
    .downscale(Hermite(linear=True))
    .final()
)
# Some filters to clean it up
deh = fine_dehalo(rescale, ss=1, planes=0)
denoise = bm3d_luma(deh, sigma=4, tr=2, profile=bm3d.Profile.FAST)
denoise = nl_means(denoise, h=0.4, tr=2, planes=[1, 2])
deband = core.placebo.Deband(denoise, threshold=1, planes=1, grain=1)
finalize_clip(deband).set_output()

 