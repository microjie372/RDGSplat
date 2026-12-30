"""RDGSplat: Render-Dedicated Geometry for Novel View Synthesis.

    rdgsplat.modules    RDGSplat on a frozen WorldMirror 2.0: the render-dedicated heads, the target adapter, the
                        residual pose head, the cameras and the render
    rdgsplat.data       NAS3R's data formats, the training view sampler and dataset, the evaluation scenes
    rdgsplat.metrics    image and pose metrics, following NAS3R
    rdgsplat.nas3r      the same method on the NAS3R backbone, run from a NAS3R checkout

Built on Tencent HY-World 2.0, licensed under the Tencent HY-World 2.0 Community License Agreement; see License.txt
and NOTICE.
"""

__version__ = "1.0.0"
