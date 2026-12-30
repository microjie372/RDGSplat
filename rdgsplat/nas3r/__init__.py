"""RDGSplat on the NAS3R backbone, run from a NAS3R checkout under NAS3R's own entry point.

Importing this package registers the ``nas3r_rdgsplat`` encoder; ``install()``, called at the start of NAS3R's
``train()``, swaps in the RDGSplat ModelWrapper. See docs/nas3r.md.
"""

import sys

import src.model.encoder as encoders
import wandb

from .encoder import EncoderRDGSplat, EncoderRDGSplatCfg

# src/config.py binds EncoderCfg when it is imported, so the encoder must be registered before that.
if "nas3r_rdgsplat" not in encoders.ENCODERS:
    encoders.ENCODERS["nas3r_rdgsplat"] = (EncoderRDGSplat, None)
    encoders.EncoderCfg = encoders.EncoderCfg | EncoderRDGSplatCfg


def install() -> None:
    """Rebinds ModelWrapper and Trainer in NAS3R's main module to their RDGSplat versions.

    Called from ``train()``, since src.main imports this package before it binds those names.
    """
    # Imported here: src.model.model_wrapper imports src.config, which must see the registered encoder.
    from .wrapper import LenientModelWrapperRDGSplat, ResidualPoseRegCapture

    # Under `python -m src.main` the main module is __main__.
    main = next((m for m in (sys.modules.get("src.main"), sys.modules.get("__main__"))
                 if m is not None and hasattr(m, "ModelWrapper")), None)
    if main is None:
        raise RuntimeError("Neither src.main nor __main__ has bound ModelWrapper yet.")
    main.ModelWrapper = LenientModelWrapperRDGSplat
    if getattr(main.Trainer, "_rdgsplat", False):
        return
    trainer_cls = main.Trainer

    def Trainer(*args, **kwargs):
        kwargs["callbacks"] = list(kwargs.get("callbacks") or []) + [ResidualPoseRegCapture()]
        # NAS3R's validation logs a wandb video, which fails while wandb is disabled; evaluation is a separate
        # mode=test run.
        if wandb.run is None:
            kwargs["num_sanity_val_steps"] = 0
            kwargs["val_check_interval"] = 10 ** 9
        return trainer_cls(*args, **kwargs)

    Trainer._rdgsplat = True
    main.Trainer = Trainer


__all__ = ["EncoderRDGSplat", "EncoderRDGSplatCfg", "install"]
