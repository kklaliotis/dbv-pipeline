import pytest

from dbv_pipeline.utils.geometry import odd_pixels, stamp_geometry

GLOBAL = dict(bands=list("ugrizy"), pixel_scale=0.2, stamp_arcsec=11.8, psf_stamp_px=35,
              split=dict(train=0.8, val=0.1, test=0.1, seed=0))
BLOCK = dict(name="t", sky_box=[53.0, 53.3, -27.95, -27.7], rubin=dict(source="tap", tracts=[5063]),
             euclid={}, copaings={}, cuts=dict(snr_min=5.0))


def test_odd_pixels():
    assert odd_pixels(11.8, 0.2) == 59
    assert odd_pixels(11.8, 0.1) == 119
    assert stamp_geometry(GLOBAL)["n_pix"] == 59 * 59 * 6


def test_dp2_config(tmp_path):
    pytest.importorskip("dp2_cutouts")
    from dbv_pipeline.utils.config import build_dp2_cutouts_config

    c = build_dp2_cutouts_config(dict(GLOBAL, dp2_cutouts=BLOCK), tmp_path)
    assert c["cuts"]["stamp_px"] == 59 and c["cuts"]["margin_px"] == 29 and c["cuts"]["diag_px"] == 117
    assert c.sky_box == [53.0, 53.3, -27.95, -27.7] and (tmp_path / "generated_config.yaml").exists()

    bad = {k: v for k, v in BLOCK.items() if k != "sky_box"}
    with pytest.raises(KeyError, match="sky_box"):
        build_dp2_cutouts_config(dict(GLOBAL, dp2_cutouts=dict(bad, skybox=[0, 1, 0, 1])), tmp_path)
    with pytest.raises(ValueError, match="global"):
        build_dp2_cutouts_config(dict(GLOBAL, dp2_cutouts=dict(BLOCK, bands="gri")), tmp_path)


def test_dp2_field_is_shared(tmp_path):
    pytest.importorskip("dp2_cutouts")
    from dbv_pipeline.utils.config import build_dp2_cutouts_config

    field = {k: v for k, v in BLOCK.items() if k != "cuts"}
    c = build_dp2_cutouts_config(dict(GLOBAL, dp2_field=field, dp2_cutouts={"cuts": {"snr_min": 5.0}}), tmp_path,
                                 label="config_test")
    assert c.name == "t" and c["cuts"]["snr_min"] == 5.0 and (tmp_path / "config_test.yaml").exists()
    with pytest.raises(ValueError, match="both"):
        build_dp2_cutouts_config(dict(GLOBAL, dp2_field=field, dp2_cutouts=dict(BLOCK)), tmp_path)


# ----------------------------------------------------------------------------- build_debvader_config
def _train_cfg(**debvader):
    return dict(bands=list("ugrizy"), pixel_scale=0.2, model_pixel_scale=0.1, stamp_arcsec=11.8,
                internal_psf={"form": "moffat", "beta": 4.765, "fwhm_arcsec": 0.5}, kernel_reg=1e-3,
                debvader=debvader)


def test_debvader_config_injects_shared_values():
    pytest.importorskip("debvader")
    from dbv_pipeline.utils.config import build_debvader_config

    c = build_debvader_config(_train_cfg(model={"latent_dim": 16, "use_z_head": True},
                                         training={"kernel_filter": "taper", "zero_weight_filled": True}),
                              "/data/iso", [1.1] * 6, psf_mean="/data/psf_mean.npy")
    assert c.data.input_shape == [59, 59, 6] and c.data.noise_factor_per_band == [1.1] * 6
    assert c.data.pixel_scale == 0.2 and c.model.pixel_scale == 0.1          # observed vs decoder grid
    assert c.model.n_out_channels == 6 and c.model.latent_dim == 16
    assert c.model.use_z_head is True                                          # user's choice is kept
    assert c.training.likelihood == "measured_noise" and c.training.forward_model == "kernel"
    assert c.training.psf_mean == "/data/psf_mean.npy" and c.training.zero_weight_filled is True
    assert c.training.loss_weights["kl"] == pytest.approx(1 / (59 * 59 * 6))
    assert c.training.kl_target_value == c.training.loss_weights["kl"]


@pytest.mark.parametrize("debvader, kwargs, match", [
    ({"training": {"psf_mean": "/x.npy"}}, {}, "set by the pipeline"),
    ({"model": {"pixel_scale": 0.2}}, {}, "set by the pipeline"),
    ({"training": {"stage": 1}}, {}, "set by the pipeline"),
    ({"training": {"not_an_option": 1}}, {}, "unknown option"),
    ({"trainng": {}}, {}, "unknown section"),
    ({"training": {"kernel_filter": "taper"}}, {}, "no psf_mean"),
    ({}, {"noise_factor": [1.0] * 5}, "other bands"),
])
def test_debvader_config_errors(debvader, kwargs, match):
    pytest.importorskip("debvader")
    from dbv_pipeline.utils.config import build_debvader_config

    args = dict(noise_factor=[1.0] * 6) | kwargs
    with pytest.raises((ValueError, KeyError), match=match):
        build_debvader_config(_train_cfg(**debvader), "/data/iso", **args)


def test_debvader_config_needs_model_pixel_scale():
    pytest.importorskip("debvader")
    from dbv_pipeline.utils.config import build_debvader_config

    cfg = _train_cfg()
    del cfg["model_pixel_scale"]
    with pytest.raises(KeyError, match="model_pixel_scale"):
        build_debvader_config(cfg, "/data/iso", [1.0] * 6)
