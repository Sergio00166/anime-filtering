# Code by Sergio00166

from vsaa.deinterlacers import NNEDI3
from vsmasktools.edge import Kirsch
from vsdenoise import bm3d
import vapoursynth as vs
core = vs.core

def NERSSAA(clip, sharpness=0.5, gpu=True):
    # Neural Edge-Reconstructing Super-Sampling Anti-Alising
    # Dont ask about the name, its tested and works
    
    luma,u,v = core.std.SplitPlanes(clip)
    sharp = core.cas.CAS(luma, sharpness=sharpness)
    mask = Kirsch().edgemask(luma)

    nnedi3 = NNEDI3(
        nns=4, nsize=2,
        qual=2, pscrn=4,
        gpu=True
    )
    prepass = core.dpid.Dpid(
        nnedi3.supersample(sharp, 2),
        width=luma.width, height=luma.height,
        lambda_=0
    )
    final = core.dpid.Dpid(
        nnedi3.supersample(prepass, 2),
        width=luma.width, height=luma.height,
        lambda_=1
    )
    mixed = core.std.MaskedMerge(
        luma, final,
        mask=mask, planes=0
    )
    return core.std.ShufflePlanes(
        [mixed, u, v],
        planes=[0, 0, 0],
        colorfamily=vs.YUV
    )

def bm3d_luma(clip, **kwargs):
    # Normal wrapper passes the entire clip to BM3D
    # what causes unnecessary overhead (10% faster).

    y,u,v = core.std.SplitPlanes(clip)
    y = core.resize.Point(y, format=vs.GRAYS)
    denoise = bm3d(y, **kwargs)
    final = core.resize.Point(denoise, format=clip.format.id)
    yuv = core.std.ShufflePlanes([final, u, v], planes=[0, 0, 0], colorfamily=vs.YUV)
    return yuv


 