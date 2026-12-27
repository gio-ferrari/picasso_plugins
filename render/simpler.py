"""SIMPLER plugin for Picasso: Render.

Adds the entry "SIMPLER..." to the Plugins menu of Render. It opens a
window with the optical parameters of a TIRF experiment, each of which is
set independently of the others:

* NA: numerical aperture of the objective
* lambda_EXC: excitation wavelength (nm)
* lambda_EM: emission wavelength (nm)
* theta_TIRF: angle of incidence of the excitation light (degrees), measured
  from the optical axis
* n_i: refractive index of the incident medium (glass / immersion oil)
* n_s: refractive index of the sample
* alpha: fraction (0 to 1) of the excitation light at the interface that is
  evanescent; the rest is taken as constant in z

The starting values are only examples; set them to those of your microscope.
The values are kept while Render is open, also when the window is closed.

"Compute CF" simulates the collected fraction (CF) of the emitted light as a
function of the distance z of the emitter from the interface, and plots it.
It uses NA, lambda_EM, n_i and n_s; the other parameters have no effect on it.
No localizations are read or changed.

It also plots the full SIMPLER decay

    F(z) = CF(z) * (alpha * exp(-z / d_exc) + 1 - alpha)

where d_exc is the penetration depth of the evanescent field:

    d_exc = lambda_EXC / (4 pi sqrt(n_i^2 sin^2(theta_TIRF) - n_s^2))

F is only defined for angles above the critical angle, arcsin(n_s / n_i).

The CF (not F) is saved in the folder of the opened localizations (of the first
channel, if there are several) as
simpler_cf_[lambda_EM]nm_[NA]_[n_s]_[n_i].txt, with the dots removed from the
numbers, e.g. simpler_cf_590nm_145_133_152.txt. The file has two tab-separated
columns without a header: z (nm) and CF. If that file already exists, the CF
is read from it instead of being simulated again; delete the file to force a
new simulation. If no localizations are open, the result is only plotted.

Works with Picasso 0.11 and 1.0.
"""

import os

import numpy as np
from matplotlib.backends.backend_qtagg import (
    FigureCanvasQTAgg,
    NavigationToolbar2QT,
)
from matplotlib.figure import Figure
from PyQt6 import QtCore, QtWidgets
from scipy.integrate import quad
from scipy.interpolate import interp1d

LIGHT_SPEED = 1

# Range of z simulated (nm)
Z_START = 0
Z_STEP = 5
Z_END = Z_STEP + 250


class SimulQ:
    """Collected fraction (CF) of the light of a dipole near an interface.

    The equation numbers in the methods are those cited in the original
    script (cf_calc.py).

    Parameters
    ----------
    lambda_0 : float
        Emission wavelength in vacuum (nm).
    n1 : float
        Refractive index of the sample.
    n3 : float
        Refractive index of the glass / immersion oil.
    na : float
        Numerical aperture of the objective, at most ``n3``.
    """

    def __init__(self, lambda_0, n1, n3, na):
        self.lambda_0 = lambda_0
        self.n1 = n1
        self.n3 = n3
        self.eps1 = self.n1**2
        self.eps3 = self.n3**2
        self.k0 = 2 * np.pi / self.lambda_0
        self.k1 = self.k0 * self.n1
        self.k3 = self.k0 * self.n3
        self.prefac_s_3 = LIGHT_SPEED * self.eps3 ** (0.5) / (8 * np.pi)
        self.na = na
        self.max_angle = np.arcsin(self.na / self.n3)

        # z range for all simulations
        self.z_arr = np.arange(Z_START, Z_END, Z_STEP)
        self.precomp_diss_powers()

    def precomp_diss_powers(self):
        self.p_t_perp_arr = np.zeros(len(self.z_arr))
        self.p_t_parall_arr = np.zeros(len(self.z_arr))
        for z_idx, zz in enumerate(self.z_arr):
            self.p_t_perp_arr[z_idx] = self.p_t_perp(zz)
            self.p_t_parall_arr[z_idx] = self.p_t_parall(zz)
        self.eta_arr = self.p_t_parall_arr / self.p_t_perp_arr

        self.p_t_perp_interp = interp1d(self.z_arr, self.p_t_perp_arr)
        self.p_t_parall_interp = interp1d(self.z_arr, self.p_t_parall_arr)
        self.eta_interp = interp1d(self.z_arr, self.eta_arr)

    def calc_q(self):
        self.q_perp_arr = np.zeros(len(self.z_arr))
        self.q_parall_arr = np.zeros(len(self.z_arr))
        self.q_arr = np.zeros(len(self.z_arr))
        for zz_idx, zz in enumerate(self.z_arr):
            self.q_perp_arr[zz_idx] = self.q_perp(zz)
            self.q_parall_arr[zz_idx] = self.q_parall(zz)

        self.q_perp_interp = interp1d(self.z_arr, self.q_perp_arr)
        self.q_parall_interp = interp1d(self.z_arr, self.q_parall_arr)

        for zz_idx, zz in enumerate(self.z_arr):
            self.q_arr[zz_idx] = self.q_final(zz)

        self.q_interp = interp1d(
            self.z_arr, self.q_arr, fill_value="extrapolate"
        )
        return self.q_interp

    @staticmethod
    def compl_sqrt_one_minxsq(xx):
        """
        square root of 1 - x**2, extended to complex numbers

        The 1 must be complex: from Python 3.14, ``1 - complex(x)**2`` has
        the imaginary part -0.0, which selects the root -1j*sqrt(x**2 - 1),
        so that evanescent waves grow with z instead of decaying.
        """
        return np.sqrt(complex(1, 0) - complex(xx) ** 2)

    def alpha(self, theta):
        return self.compl_sqrt_one_minxsq((self.n3 / self.n1) * np.sin(theta))

    def refl_fac_p(self, v):
        """
        generalized Fresnel coeff for reflected light, p polarization
        """
        cos1 = self.compl_sqrt_one_minxsq(v)
        cos3 = self.compl_sqrt_one_minxsq((self.n1 / self.n3) * v)
        return (self.n3 * cos1 - self.n1 * cos3) / (
            self.n1 * cos3 + self.n3 * cos1
        )

    def trans_fac_p(self, v):
        """
        generalized Fresnel coeff for transmitted light, p polarization
        """
        return (1 + self.refl_fac_p(v)) * (self.n1 / self.n3)

    def refl_fac_s(self, v):
        """
        generalized Fresnel coeff for reflected light, s polarization
        """
        cos1 = self.compl_sqrt_one_minxsq(v)
        cos3 = self.compl_sqrt_one_minxsq((self.n1 / self.n3) * v)
        return (self.n1 * cos1 - self.n3 * cos3) / (
            self.n1 * cos1 + self.n3 * cos3
        )

    def trans_fac_s(self, v):
        """
        generalized Fresnel coeff for transmitted light, s polarization
        """
        return 1 + self.refl_fac_s(v)

    def p_t_perp_integrand(self, v, zz):
        """
        Eq 38
        """
        cos1 = self.compl_sqrt_one_minxsq(v)
        phase = np.exp(1j * 2 * self.k1 * zz * cos1)
        return (v / cos1 * (v**2 * (1 + self.refl_fac_p(v) * phase))).real

    def p_t_parall_integrand(self, v, zz):
        """
        Eq 38
        """
        cos1 = self.compl_sqrt_one_minxsq(v)
        phase = np.exp(1j * 2 * self.k1 * zz * cos1)
        s_term = 1 + self.refl_fac_s(v) * phase
        p_term = (1 - v**2) * (1 - self.refl_fac_p(v) * phase)
        return (v / cos1 * (s_term + p_term) / 2).real

    def _p_t(self, integrand, zz):
        """
        Eq 38, integrated from 0 to infinity
        """
        integral_0to1, _ = quad(integrand, 0, 1, args=(zz,))
        integral_1toinf, _ = quad(integrand, 1, np.inf, args=(zz,))
        integral_0toinf = integral_0to1 + integral_1toinf
        return (
            LIGHT_SPEED
            * self.k1**4
            / (2 * self.eps1 ** (3 / 2))
            * integral_0toinf
        )

    def p_t_perp(self, zz):
        return self._p_t(self.p_t_perp_integrand, zz)

    def p_t_parall(self, zz):
        return self._p_t(self.p_t_parall_integrand, zz)

    def e_mu_p_sq(self, zz, theta):
        """
        Eq 35b
        """
        trans = self.trans_fac_p((self.n3 / self.n1) * np.sin(theta))
        phase = np.exp(1j * self.k3 * self.alpha(theta) * zz)
        return (
            self.k3**4
            * np.cos(theta) ** 2
            * abs(trans * phase) ** 2
            / (self.eps1 * self.eps3)
        )

    def e_mu_s_sq(self, zz, theta):
        """
        Eq 36b
        """
        alpha = self.alpha(theta)
        trans = self.trans_fac_s((self.n3 / self.n1) * np.sin(theta))
        phase = np.exp(1j * self.k1 * alpha * zz)
        return (
            self.k3**4
            * np.cos(theta) ** 2
            * abs(trans * phase) ** 2
            / (self.eps1 * self.eps3 * abs(alpha) ** 2)
        )

    def e_mu_z_sq(self, zz, theta):
        """
        Eq 37b
        """
        alpha = self.alpha(theta)
        trans = self.trans_fac_p((self.n3 / self.n1) * np.sin(theta))
        phase = np.exp(1j * self.k1 * alpha * zz)
        return (
            self.k3**4
            * np.cos(theta) ** 2
            * np.sin(theta) ** 2
            * abs(trans * phase) ** 2
            / (self.eps1**2 * abs(alpha) ** 2)
        )

    def s_hat_perp(self, theta, zz):
        """
        Eq 43
        """
        return (
            self.prefac_s_3
            * self.e_mu_z_sq(zz, theta)
            / self.p_t_perp_interp(zz)
        )

    def s_hat_perp_timessin(self, theta, zz):
        return np.sin(theta) * self.s_hat_perp(theta, zz)

    def s_hat_parall(self, theta, zz):
        """
        Eq 44
        """
        return (
            self.prefac_s_3
            / (2 * self.p_t_parall_interp(zz))
            * (self.e_mu_p_sq(zz, theta) + self.e_mu_s_sq(zz, theta))
        )

    def s_hat_parall_timessin(self, theta, zz):
        return np.sin(theta) * self.s_hat_parall(theta, zz)

    def q_perp(self, zz):
        """
        Eq 49
        """
        integral, _ = quad(
            self.s_hat_perp_timessin, 0, self.max_angle, args=(zz,)
        )
        return 2 * np.pi * integral

    def q_parall(self, zz):
        """
        Eq 49
        """
        integral, _ = quad(
            self.s_hat_parall_timessin, 0, self.max_angle, args=(zz,)
        )
        return 2 * np.pi * integral

    def perp_dir_weight(self, thetap, zz):
        eta = self.eta_interp(zz)
        return 0.5 * np.sin(thetap) / (1 + eta * np.tan(thetap) ** 2)

    def parall_dir_weight(self, thetap, zz):
        eta = self.eta_interp(zz)
        return 0.5 * np.sin(thetap) / (1 + (1 / (eta * np.tan(thetap) ** 2)))

    def q_final(self, zz):
        perp_weight, _ = quad(self.perp_dir_weight, 0, np.pi, args=(zz,))
        parall_weight, _ = quad(self.parall_dir_weight, 0, np.pi, args=(zz,))
        return (
            self.q_perp_interp(zz) * perp_weight
            + self.q_parall_interp(zz) * parall_weight
        )


def penetration_depth(lambda_exc, n_i, n_s, theta_tirf):
    """Penetration depth of the evanescent field, in units of ``lambda_exc``.

    Parameters
    ----------
    lambda_exc : float
        Excitation wavelength in vacuum.
    n_i, n_s : float
        Refractive indices of the incident medium and of the sample.
    theta_tirf : float
        Angle of incidence (degrees).

    Returns
    -------
    d_exc : float or None
        None if the angle is not above the critical angle, in which case
        there is no evanescent field.
    """
    root_arg = n_i**2 * np.sin(np.radians(theta_tirf)) ** 2 - n_s**2
    if root_arg <= 0:
        return None
    return float(lambda_exc / (4 * np.pi) / np.sqrt(root_arg))


def simpler_decay(z, cf, alpha, d_exc):
    """Full SIMPLER decay F(z), see the docstring of this file."""
    return cf * (alpha * np.exp(-z / d_exc) + (1 - alpha))


class CFPlotWindow(QtWidgets.QDialog):
    """Window with the plot of the CF and of the SIMPLER decay against z."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("SIMPLER: CF and decay")
        self.resize(640, 480)
        self.figure = Figure(layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.figure)
        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(self.canvas)
        layout.addWidget(NavigationToolbar2QT(self.canvas, self))
        self.saved_label = QtWidgets.QLabel()
        self.saved_label.setWordWrap(True)
        # a long path must not widen the window; the tooltip shows all of it
        self.saved_label.setMinimumWidth(1)
        self.saved_label.setTextInteractionFlags(
            QtCore.Qt.TextInteractionFlag.TextSelectableByMouse
        )
        layout.addWidget(self.saved_label)

    def plot(self, z, cf, params, decay=None, d_exc=None):
        """Plot ``cf`` and, if given, ``decay`` against ``z``, replacing the
        previous plot."""
        self.figure.clear()
        ax = self.figure.add_subplot()
        ax.plot(z, cf, label="CF")
        if decay is not None:
            ax.plot(z, decay, label="F (SIMPLER decay)")
        ax.set_xlim(z[0], z[-1])
        ax.set_ylim(0, 1)
        ax.set_xlabel("z [nm]")
        ax.set_ylabel("CF, F")
        ax.legend()
        title = (
            f"NA = {params['NA']:.2f}, "
            rf"$\lambda_{{EM}}$ = {params['lambda_em']} nm, "
            f"$n_i$ = {params['n_i']:.2f}, $n_s$ = {params['n_s']:.2f}"
        )
        if decay is not None:
            title += (
                "\n"
                rf"$\lambda_{{EXC}}$ = {params['lambda_exc']} nm, "
                rf"$\theta_{{TIRF}}$ = {params['theta_tirf']:.2f}°, "
                rf"$\alpha$ = {params['alpha']:.2f}, "
                f"$d_{{exc}}$ = {d_exc:.1f} nm"
            )
        ax.set_title(title, fontsize="medium")
        self.canvas.draw_idle()


class SimplerWindow(QtWidgets.QDialog):
    """Window with the optical parameters.

    Attributes
    ----------
    na : QtWidgets.QDoubleSpinBox
        Numerical aperture of the objective.
    lambda_exc : QtWidgets.QSpinBox
        Excitation wavelength (nm), an integer.
    lambda_em : QtWidgets.QSpinBox
        Emission wavelength (nm), an integer.
    theta_tirf : QtWidgets.QDoubleSpinBox
        Angle of incidence of the excitation light (degrees).
    n_i : QtWidgets.QDoubleSpinBox
        Refractive index of the incident medium (glass / immersion oil).
    n_s : QtWidgets.QDoubleSpinBox
        Refractive index of the sample.
    alpha : QtWidgets.QDoubleSpinBox
        Evanescent fraction of the excitation light, from 0 to 1.
    compute_cf_button : QtWidgets.QPushButton
        Loads or simulates the CF and shows its plot.
    cf_result : dict or None
        The last result, for further calculations: "z" (nm), "cf" and
        "decay" (the SIMPLER decay F) are arrays of the same length, "d_exc"
        is the penetration depth (nm) and "params" the parameters they belong
        to (see ``parameters``). "decay" and "d_exc" are None if there is no
        evanescent field. None if there is no CF yet or the last attempt
        failed.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("SIMPLER")
        self.setMinimumWidth(280)

        self.na = self._spin_box(
            value=1.49,
            maximum=2.0,
            step=0.01,
            tooltip="Numerical aperture of the objective",
        )
        self.lambda_exc = self._spin_box(
            value=640,
            maximum=2000,
            step=1,
            suffix=" nm",
            tooltip="Excitation wavelength",
            integer=True,
        )
        self.lambda_em = self._spin_box(
            value=680,
            maximum=2000,
            step=1,
            suffix=" nm",
            tooltip="Emission wavelength",
            integer=True,
        )
        self.theta_tirf = self._spin_box(
            value=70.0,
            maximum=90.0,
            step=0.1,
            suffix=" °",
            tooltip=(
                "Angle of incidence of the excitation light, measured from "
                "the optical axis"
            ),
        )
        self.n_i = self._spin_box(
            value=1.52,
            minimum=1.0,
            maximum=3.0,
            step=0.01,
            tooltip=(
                "Refractive index of the incident medium (glass / immersion "
                "oil)"
            ),
        )
        self.n_s = self._spin_box(
            value=1.33,
            minimum=1.0,
            maximum=3.0,
            step=0.01,
            tooltip="Refractive index of the sample",
        )
        self.alpha = self._spin_box(
            value=0.9,
            maximum=1.0,
            step=0.01,
            tooltip=(
                "Fraction of the excitation light at the interface that is "
                "evanescent; the rest is constant in z"
            ),
        )

        layout = QtWidgets.QFormLayout(self)
        layout.addRow("NA", self.na)
        layout.addRow(QtWidgets.QLabel("λ<sub>EXC</sub>"), self.lambda_exc)
        layout.addRow(QtWidgets.QLabel("λ<sub>EM</sub>"), self.lambda_em)
        layout.addRow(QtWidgets.QLabel("θ<sub>TIRF</sub>"), self.theta_tirf)
        layout.addRow(QtWidgets.QLabel("n<sub>i</sub>"), self.n_i)
        layout.addRow(QtWidgets.QLabel("n<sub>s</sub>"), self.n_s)
        layout.addRow("α", self.alpha)

        self.cf_result = None
        self.cf_window = None
        self.compute_cf_button = QtWidgets.QPushButton("Compute CF")
        self.compute_cf_button.setToolTip(
            "Collected fraction of the emitted light as a function of z. Read "
            "from the file next to the opened localizations if it exists, "
            "otherwise simulated (takes a few seconds) and saved there. Also "
            "plots the SIMPLER decay F(z)"
        )
        self.compute_cf_button.clicked.connect(self.compute_cf)
        layout.addRow(self.compute_cf_button)

    @staticmethod
    def _spin_box(
        value, maximum, step, tooltip, suffix="", minimum=0, integer=False
    ):
        """Number field from ``minimum`` to ``maximum``, holding an integer
        or a number rounded to two decimals."""
        if integer:
            box = QtWidgets.QSpinBox()
        else:
            box = QtWidgets.QDoubleSpinBox()
            box.setDecimals(2)
        box.setRange(minimum, maximum)
        box.setSingleStep(step)
        box.setSuffix(suffix)
        box.setValue(value)
        box.setToolTip(tooltip)
        return box

    def parameters(self):
        """Return the current values as a dict, wavelengths in nm and the
        angle in degrees."""
        return {
            "NA": self.na.value(),
            "lambda_exc": self.lambda_exc.value(),
            "lambda_em": self.lambda_em.value(),
            "theta_tirf": self.theta_tirf.value(),
            "n_i": self.n_i.value(),
            "n_s": self.n_s.value(),
            "alpha": self.alpha.value(),
        }

    @staticmethod
    def cf_filename(params):
        """Name of the file with the CF simulated with ``params``."""
        na, n_s, n_i = (
            f"{params[key]:.2f}".replace(".", "")
            for key in ("NA", "n_s", "n_i")
        )
        return f"simpler_cf_{params['lambda_em']}nm_{na}_{n_s}_{n_i}.txt"

    def cf_path(self, params):
        """Path of the CF file next to the opened localizations, None if no
        localizations are open."""
        view = getattr(self.parent(), "view", None)
        paths = getattr(view, "locs_paths", None)
        if not paths:
            return None
        folder = os.path.dirname(os.path.abspath(paths[0]))
        return os.path.join(folder, self.cf_filename(params))

    @staticmethod
    def load_cf(path):
        """Read z and CF from a file; ValueError if it is not valid."""
        data = np.loadtxt(path, ndmin=2)
        if data.shape[0] < 2 or data.shape[1] != 2:
            raise ValueError("expected two columns, z and CF")
        z, cf = data.T
        if not np.isfinite(data).all() or (np.diff(z) <= 0).any():
            raise ValueError("expected finite numbers with increasing z")
        return z, cf

    def save_cf(self, path, z, cf):
        """Save z and CF; return where, or why they were not saved."""
        if path is None:
            return "Not saved: no localizations are open."
        try:
            np.savetxt(
                path,
                np.column_stack((z, cf)),
                fmt=("%d", "%.6f"),
                delimiter="\t",
            )
        except OSError as error:
            QtWidgets.QMessageBox.warning(
                self, "SIMPLER", f"The CF could not be saved:\n{error}"
            )
            return "Not saved: the file could not be written."
        return f"Saved to {path}"

    def simulate_cf(self, params):
        """Run the simulation; return it, or None if it failed."""
        QtWidgets.QApplication.setOverrideCursor(
            QtCore.Qt.CursorShape.WaitCursor
        )
        try:
            simul_q = SimulQ(
                lambda_0=params["lambda_em"],
                n1=params["n_s"],
                n3=params["n_i"],
                na=params["NA"],
            )
            simul_q.calc_q()
        except Exception as error:
            QtWidgets.QApplication.restoreOverrideCursor()
            QtWidgets.QMessageBox.critical(
                self, "SIMPLER", f"The CF could not be computed:\n{error}"
            )
            return None
        QtWidgets.QApplication.restoreOverrideCursor()
        return simul_q

    def compute_cf(self):
        """Load the CF of the current values if its file exists, otherwise
        simulate and save it; derive the SIMPLER decay from it, keep both in
        ``cf_result`` and plot them."""
        self.cf_result = None
        params = self.parameters()
        if (
            min(params["lambda_em"], params["lambda_exc"]) <= 0
            or not 0 < params["NA"] <= params["n_i"]
        ):
            QtWidgets.QMessageBox.warning(
                self,
                "SIMPLER",
                "To compute the CF, the wavelengths and the NA must be above "
                "0, and the NA cannot be larger than n_i.",
            )
            return

        path = self.cf_path(params)
        if path is not None and os.path.exists(path):
            try:
                z, cf = self.load_cf(path)
            except (OSError, ValueError) as error:
                QtWidgets.QMessageBox.warning(
                    self,
                    "SIMPLER",
                    f"The existing CF file could not be read:\n{path}\n\n"
                    f"{error}\n\nDelete or rename it to simulate the CF "
                    "again.",
                )
                return
            message = f"Loaded from {path}"
        else:
            simul_q = self.simulate_cf(params)
            if simul_q is None:
                return
            z, cf = simul_q.z_arr, simul_q.q_arr
            message = self.save_cf(path, z, cf)

        d_exc = penetration_depth(
            params["lambda_exc"],
            params["n_i"],
            params["n_s"],
            params["theta_tirf"],
        )
        if d_exc is None:
            decay = None
            message += (
                "\nF(z) not computed: there is no evanescent field, because "
                "the TIRF angle is not above the critical angle."
            )
        else:
            decay = simpler_decay(z, cf, params["alpha"], d_exc)

        self.cf_result = {
            "z": z,
            "cf": cf,
            "decay": decay,
            "d_exc": d_exc,
            "params": params,
        }
        if self.cf_window is None:
            self.cf_window = CFPlotWindow(self)
        self.cf_window.saved_label.setText(f"CF: {message}")
        self.cf_window.saved_label.setToolTip(message)
        self.cf_window.plot(z, cf, params, decay, d_exc)
        self.cf_window.show()
        self.cf_window.raise_()
        self.cf_window.activateWindow()


class Plugin:
    """Adds the SIMPLER window to the Plugins menu of Picasso: Render."""

    def __init__(self, window):
        self.name = "render"
        self.window = window
        self.simpler_window = None

    def execute(self):
        """Add the menu entry; called when Render builds its menus."""
        action = self.window.plugin_menu.addAction("SIMPLER...")
        action.triggered.connect(self.open_window)

    def open_window(self):
        """Show the window, which is created the first time."""
        if self.simpler_window is None:
            self.simpler_window = SimplerWindow(self.window)
        self.simpler_window.show()
        self.simpler_window.raise_()
        self.simpler_window.activateWindow()
