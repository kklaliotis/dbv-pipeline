"""Translate the pipeline configuration into the configuration objects of the libraries it calls.

The pipeline owns the shared values (bands, pixel scale, stamp size, splits): they are written once, in the
``global`` section, and injected here. A library block that tries to set one of them is an error.
"""

import copy
import dataclasses
from pathlib import Path

import yaml

from .geometry import odd_pixels, stamp_geometry

########### DP2-cutouts configuration ################

# Keys of a ``dp2_cutouts:`` block that the pipeline sets itself.
_DP2_INJECTED = ("data_root", "bands", "pixel_scale", "psf_px", "split")
# Keys of ``dp2_cutouts.cuts`` derived from the stamp size.
_DP2_CUTS_INJECTED = ("stamp_px", "margin_px", "diag_px", "aperture_radii")
# Sections DP2-cutouts needs for the catalogue steps (rubin_catalog, euclid_catalog, copaings, catalog_table).
_DP2_REQUIRED = ("name", "sky_box", "rubin", "euclid", "copaings", "cuts")


def build_dp2_cutouts_config(cfg, work_dir, required=_DP2_REQUIRED, label="generated_config"):
    """ceci stage configuration (global section merged in) -> ``dp2_cutouts.config.Config``.

    The DP2-cutouts configuration is assembled from two blocks:
      global.dp2_field    what every DP2-cutouts step needs to know about the field: name, sky_box, butler,
                          rubin, euclid, copaings (written once, shared by SelectSources and MakeCutouts)
      <stage>.dp2_cutouts what only this stage needs (cuts, pixels, masking, export, ...)
    A key may appear in only one of the two.

    ``data_root`` is set to ``work_dir``: the DP2-cutouts tree is a working area, the declared outputs of the
    stage are copied out of it. The generated configuration is also written to
    ``work_dir/generated_config.yaml`` so that a step can be re-run by hand with
    ``dp2-cutouts <that file> <step>`` (one file per `label`, so that two stages do not overwrite each other).
    """
    from dp2_cutouts.config import Config

    if "dp2_cutouts" not in cfg:
        raise KeyError("this stage needs a `dp2_cutouts:` block in its configuration")
    field = copy.deepcopy(dict(cfg.get("dp2_field") or {}))
    stage = copy.deepcopy(dict(cfg["dp2_cutouts"]))
    both = sorted(set(field) & set(stage))
    if both:
        raise ValueError(f"{both} set in both global.dp2_field and the stage's dp2_cutouts block: keep one")
    ceci_cfg = {**field, **stage}

    clash = sorted(set(ceci_cfg) & set(_DP2_INJECTED))
    if clash:
        raise ValueError(f"dp2_cutouts: {clash} are set by the pipeline's global section")
    missing = [k for k in required if k not in ceci_cfg]
    if missing:
        raise KeyError(f"dp2_cutouts: missing {missing}")
    if ceci_cfg["rubin"].get("source", "tap") == "butler" and "butler" not in ceci_cfg:
        raise KeyError("dp2_cutouts.rubin.source is 'butler' but there is no dp2_cutouts.butler block")
    box = ceci_cfg["sky_box"]
    if len(box) != 4 or not (box[0] < box[1] and box[2] < box[3]):
        raise ValueError(f"dp2_cutouts.sky_box must be [ra_min, ra_max, dec_min, dec_max], got {box}")

    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    ceci_cfg["data_root"] = str(work_dir)
    ceci_cfg["bands"] = "".join(cfg["bands"])
    ceci_cfg["pixel_scale"] = float(cfg["pixel_scale"])
    ceci_cfg["psf_px"] = int(cfg["psf_stamp_px"])
    ceci_cfg["split"] = dict(cfg["split"])

    cuts = ceci_cfg.setdefault("cuts", {})
    clash = sorted(set(cuts) & set(_DP2_CUTS_INJECTED))
    if clash:
        raise ValueError(f"dp2_cutouts.cuts: {clash} are derived from global.stamp_arcsec")
    n = odd_pixels(cfg["stamp_arcsec"], cfg["pixel_scale"])
    cuts.update(stamp_px=n, margin_px=n // 2, diag_px=2 * (n - 1) + 1, aperture_radii=[n // 2, n - 1])

    path = work_dir / f"{label}.yaml"
    with open(path, "w") as f:
        yaml.safe_dump(ceci_cfg, f, sort_keys=False)
    return Config(raw=ceci_cfg, path=path)


############ DEBVADER configuration ################

# Values the pipeline owns. A user must not set these in the `debvader:` block.
_INJECTED = {
    "data": ("dataset_path", "input_shape", "normalization", "bands", "pixel_scale", "noise_factor_per_band"),
    "model": ("n_out_channels", "pixel_scale"),     # pixel_scale: grid the decoder renders on (model_pixel_scale)
    # stage: not set here (TrainingConfig.stage counts 0/1, the pipeline 1/2; api.train takes its own stage), but
    # reserved so that a yaml cannot set it either. psf_mean: a declared ceci input, passed as an argument.
    "training": ("likelihood", "forward_model", "internal_psf", "kernel_reg", "stage", "psf_mean"),
}


def build_debvader_config(cfg: dict, dataset_dir: str, noise_factor: list, psf_mean=None):
    """ceci stage configuration (global section merged in) -> ``debvader.utils.config.Config``.

    The user's ``debvader: {data, model, training}`` block is checked (unknown options and options the pipeline
    owns are errors), then the shared values are injected: dataset path and stamp shape, bands, the data and model
    pixel scales, the measured-noise likelihood with its per-band noise factor f_b, the kernel forward model with
    G_int and its regularisation, and the path of psf_mean.npy (MeasurePSF), required by kernel_filter "taper".
    Choices that are not shared values (model heads, taper settings, zero_weight_filled, ...) stay the user's.
    """
    from debvader.utils.config import Config, DataConfig, ModelConfig, TrainingConfig

    user = cfg.get("debvader", {}) or {}
    cfg_classes = {"data": DataConfig, "model": ModelConfig, "training": TrainingConfig}
    unknown_sections = sorted(set(user) - set(cfg_classes))
    if unknown_sections:
        raise ValueError(f"debvader: unknown section(s) {unknown_sections}; expected data, model, training")
    sections = {}
    for name, cls in cfg_classes.items():
        given = dict(user.get(name, {}) or {})
        valid = {f.name for f in dataclasses.fields(cls)}
        unknown = sorted(set(given) - valid)
        if unknown:
            raise ValueError(f"debvader.{name}: unknown option(s) {unknown}")
        clash = sorted(set(given) & set(_INJECTED[name]))
        if clash:
            raise ValueError(f"debvader.{name}: {clash} are set by the pipeline")
        sections[name] = given

    geom = stamp_geometry(cfg)
    noise_factor = [float(v) for v in noise_factor]
    if len(noise_factor) != geom["n_bands"]:
        raise ValueError(f"noise_factor has {len(noise_factor)} values for {geom['n_bands']} bands {list(cfg['bands'])}: "
                         "the noise model was made for other bands")
    if "model_pixel_scale" not in cfg:
        raise KeyError("model_pixel_scale (global) is missing from this stage's configuration: declare it in the "
                       "stage's config_options")

    sections["data"].update(
        dataset_path=str(dataset_dir),
        input_shape=geom["input_shape"],
        normalization=["nonlinear"],
        bands=list(cfg["bands"]),
        pixel_scale=float(cfg["pixel_scale"]),            # observed grid
        noise_factor_per_band=noise_factor)
    sections["model"].update(
        n_out_channels=geom["n_bands"],                    # measured-noise likelihood: one output per band
        pixel_scale=float(cfg["model_pixel_scale"]))       # decoder grid, where G_int is defined
    sections["training"].update(
        likelihood="measured_noise",
        forward_model="kernel",
        internal_psf=dict(cfg["internal_psf"]),
        kernel_reg=float(cfg["kernel_reg"]),
        psf_mean=str(psf_mean) if psf_mean else "")
    if sections["training"].get("kernel_filter", "none") == "taper" and not psf_mean:
        raise ValueError('debvader.training.kernel_filter is "taper" but no psf_mean was given (MeasurePSF output)')

    lw = dict(sections["training"].get("loss_weights", {}))
    lw.setdefault("recon", 1.0)
    lw.setdefault("kl", 1.0 / geom["n_pix"])
    sections["training"]["loss_weights"] = lw
    sections["training"].setdefault("kl_target_value", lw["kl"])

    return Config(data=DataConfig(**sections["data"]), model=ModelConfig(**sections["model"]),
                  training=TrainingConfig(**sections["training"]))
