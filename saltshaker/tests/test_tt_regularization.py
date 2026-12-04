"""Regularization of TT surfaces.

TT surfaces are regularized through their cores expanded to B-spline coefficients.
These tests build SALTResids objects from testdata/ for B-spline and for TT surfaces
and check that the TT penalties are the B-spline penalties of the expanded surface.
"""
import unittest

import numpy as np
import jax
from jax import numpy as jnp

from saltshaker.training.TrainSALT import TrainSALT, RunTraining
from saltshaker.training import saltresids
from saltshaker.training.tt_surfaces import params_to_tt_cores, tt_cores_to_params
from saltshaker.util import readutils

CONFIG = 'testdata/test.conf'


def _residsobject(overrides):
    """A SALTResids object and its initial parameters for testdata/test.conf with the given options."""
    salt = TrainSALT()
    # An explicit list, so pytest's own command line is not parsed
    RunTraining().get_config_options(salt, CONFIG, overrides)
    datadict = readutils.rdAllData(
        'testdata/data/SALT3TRAIN_K21_CSPDR3/SALT3TRAIN_K21_CSPDR3.LIST', False,
        dospec=True, peakmjdlist='testdata/test_pkmjd.LIST', binspecres=None,
        snparlist='testdata/test_pars.LIST', maxsn=None,
        specrecallist='testdata/test_spcrl.LIST')
    kcordict = readutils.rdkcor(['CSP'], salt.options)
    salt.kcordict = kcordict
    x, configuration = salt.initialParameters(datadict)
    return saltresids.SALTResids(datadict, kcordict, configuration, salt.options), np.asarray(x)


def _penalties(resids, x):
    return [np.asarray(f(x, resids.neff)) for f in
            (resids.dyadicRegularization, resids.phaseGradientRegularization,
             resids.waveGradientRegularization)]


class test_tt_regularization(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.bs, cls.xbs = _residsobject([])
        assert cls.bs.regularize, f'{CONFIG} must have regularize = True for these tests'
        # At full rank (the number of phase coefficients) TT can represent any B-spline surface
        cls.nphase = cls.bs.phaseknotloc.size - cls.bs.bsorder - 1
        cls.tt, cls.xtt = _residsobject(
            ['--surface_type', 'tt', '--tt_rank', str(cls.nphase), '--tt_mass_bins', '0'])

    def test_matrices_act_on_bspline_coefficients(self):
        for m in (self.tt.componentderiv, self.tt.dcompdphasederiv,
                  self.tt.dcompdwavederiv, self.tt.ddcompdwavedphase):
            self.assertEqual(m.shape[1], self.tt.n_bspline_coeffs)
            self.assertEqual(m.shape, self.bs.componentderiv.shape)
            self.assertGreater(m.nse, 0)

    def test_expansion_at_full_rank_reproduces_bspline_start(self):
        coeffs = np.asarray(self.tt.componentcoeffs(self.xtt))
        expected = self.xbs[self.bs.icomponents]
        # The B-spline start replaces negative M0 coefficients with 1e-4; the TT start does not
        floored = np.zeros(coeffs.shape, bool)
        floored[0] = coeffs[0] < 0
        self.assertTrue(np.all(expected[floored] == 1e-4))
        np.testing.assert_allclose(coeffs[~floored], expected[~floored], rtol=0,
                                   atol=1e-10 * np.abs(expected).max())

    def test_penalties_equal_bspline_penalties_of_expanded_surface(self):
        np.testing.assert_array_equal(self.tt.neff, self.bs.neff)
        xbs = self.xbs.copy()
        xbs[self.bs.icomponents] = np.asarray(self.tt.componentcoeffs(self.xtt))
        for name, ptt, pbs in zip(('dyadic', 'phase', 'wave'),
                                  _penalties(self.tt, self.xtt), _penalties(self.bs, xbs)):
            with self.subTest(name):
                self.assertGreater(np.abs(pbs).max(), 0)
                np.testing.assert_allclose(ptt, pbs, rtol=0, atol=1e-9 * np.abs(pbs).max())

    def test_penalties_do_not_depend_on_core_gauge(self):
        """core_phase @ A and inv(A) @ core_wave give the same surface and the same penalty."""
        rng = np.random.default_rng(3)
        x2 = self.xtt.copy()
        for idx, sizes in zip(self.tt.icomponents, self.tt.tt_core_sizes):
            core_phase, core_wave, _ = params_to_tt_cores(self.xtt[idx], sizes)
            a = np.eye(self.nphase) + 0.3 * rng.standard_normal((self.nphase, self.nphase))
            x2[idx], _ = tt_cores_to_params(core_phase @ a, np.linalg.solve(a, core_wave))
        components = self.tt.icomponents.ravel()
        self.assertGreater(np.abs(x2[components] - self.xtt[components]).max(), 1e-3)
        for p1, p2 in zip(_penalties(self.tt, self.xtt), _penalties(self.tt, x2)):
            np.testing.assert_allclose(p2, p1, rtol=0, atol=1e-8 * np.abs(p1).max())

    def test_gradient_with_respect_to_cores(self):
        def total(x):
            return sum(jnp.sum(f(x, self.tt.neff) ** 2) for f in
                       (self.tt.dyadicRegularization, self.tt.phaseGradientRegularization,
                        self.tt.waveGradientRegularization))

        x = jnp.asarray(self.xtt)
        grad = np.asarray(jax.grad(total)(x))
        components = self.tt.icomponents.ravel()
        self.assertGreater(np.abs(grad[components]).max(), 0)
        rng = np.random.default_rng(4)
        for _ in range(3):
            d = np.zeros_like(self.xtt)
            d[components] = rng.standard_normal(components.size) * np.abs(self.xtt[components]).mean()
            h = 1e-6
            numeric = (total(x + h * d) - total(x - h * d)) / (2 * h)
            np.testing.assert_allclose(grad @ d, numeric, rtol=1e-4)

    def test_mass_axis_with_regularization_is_refused(self):
        with self.assertRaises(NotImplementedError):
            _residsobject(['--surface_type', 'tt', '--tt_rank', '3', '--tt_mass_bins', '3'])


if __name__ == '__main__':
    unittest.main()
