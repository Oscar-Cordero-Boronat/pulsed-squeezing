import tqdm
import os
import matplotlib.pyplot as plt
from scipy.sparse.linalg import eigsh
import numpy as np
import numexpr as ne
import matplotlib.image as mpimg
from matplotlib import gridspec
from scipy.integrate import cumulative_trapezoid
import ipywidgets as widgets
from ipywidgets import interact
import time

from .squeezing import TheoreticalPulsedSqueezing

class TheoreticalPulsed1D:
    """
    1D parameter sweep for pulsed squeezing simulations.

    Allows sweeping a single system or pulse parameter while
    tracking the resulting antisqueezing and Schmidt number.
    """

    # Pretty labels for plotting
    LABELS = {
        "pump_power": r"$\frac{\text{Peak Pump Power}}{\text{Threshold Power}}$",
        "simulation_time": r"Simulation Time [ns]",
        "N_points": r"Number of Points",
        "R_s": r"Signal Mirror Reflectivity [%]",
        "R_p": r"Pump Mirror Reflectivity [%]",
        "L_s": r"Loss Signal [%]",
        "L_p": r"Loss Pump [%]",
        "tau_cav": r"Cavity Round Trip [ns]",
        "t_start": r"Pulse Start [ns]",
        "t_rise": r"Pulse Rise [ns]",
        "t_plateau": r"Pulse Plateau [ns]",
        "t_fall": r"Pulse Fall [ns]"
    }

    def __init__(self, pump_power, simulation_time, N_points,
                 R_s=94.5, R_p=73.4, L_s=0.2, L_p=0.2, tau_cav=222e-3):
        """
        Initialize the simulation class.

        Parameters
        ----------
        pump_power : float
            Peak pump power normalized to threshold.
        simulation_time : float
            Total simulation time (ns).
        N_points : int
            Number of time points in simulation.
        R_s, R_p : float
            Mirror reflectivities [%].
        L_s, L_p : float
            Signal and pump losses [%].
        tau_cav : float
            Cavity round-trip time (ns).
        """

        # Store system parameters
        self.params = {
            "pump_power": pump_power,
            "simulation_time": simulation_time,
            "N_points": N_points,
            "R_s": R_s,
            "R_p": R_p,
            "L_s": L_s,
            "L_p": L_p,
            "tau_cav": tau_cav
        }

        # Default trapezoidal pulse parameters
        self.pulse_params = {
            "t_start": 3,
            "t_rise": 0,
            "t_plateau": 5,
            "t_fall": 0
        }

        # Sweep-related attributes
        self.sweep_param = None
        self.x_values = None
        self.results = {"antisq": [], "schmidt": []}

    def set_pulse_params(self, **kwargs):
        """Update pulse parameters. Accepts any subset of 't_start', 't_rise', 't_plateau', 't_fall'."""
        for k, v in kwargs.items():
            if k not in self.pulse_params:
                raise ValueError(f"Invalid pulse parameter: {k}")
            self.pulse_params[k] = v

    def _detect_sweep_param(self):
        """
        Detect which single parameter is being swept.
        Only one parameter may be an array; others must be scalars.
        """
        sweep_candidates = []

        # Check system params
        for k, v in self.params.items():
            if hasattr(v, "__iter__") and not isinstance(v, str):
                sweep_candidates.append(k)

        # Check pulse params
        for k, v in self.pulse_params.items():
            if hasattr(v, "__iter__") and not isinstance(v, str):
                sweep_candidates.append(k)

        if len(sweep_candidates) == 0:
            raise ValueError("One parameter must be an array for sweeping.")
        elif len(sweep_candidates) > 1:
            raise ValueError("Only one parameter can be an array for sweeping.")

        self.sweep_param = sweep_candidates[0]

        # Extract x-values
        if self.sweep_param in self.params:
            self.x_values = np.array(self.params[self.sweep_param])
        else:
            self.x_values = np.array(self.pulse_params[self.sweep_param])

    def run(self):
        """
        Run the 1D sweep simulation.
        """
        self._detect_sweep_param()
        self.results = {"antisq": [], "schmidt": [], "sq" : []}

        for val in tqdm.tqdm(self.x_values, desc=f"Sweeping {self.sweep_param}"):
            sys_copy = self.params.copy()
            pulse_copy = self.pulse_params.copy()

            if self.sweep_param in sys_copy:
                sys_copy[self.sweep_param] = val
            else:
                pulse_copy[self.sweep_param] = val

            # Run the actual simulation
            b = TheoreticalPulsedSqueezing(**sys_copy)
            b.simulate_trapezoid_pulse(**pulse_copy)

            self.results["antisq"].append(b.antisqueezing)
            self.results["schmidt"].append(b.schmidt)
            self.results["sq"].append(b.squeezing)

    def plot(self):
        """Plot antisqueezing and Schmidt number versus the sweep parameter."""
        x_label = self.LABELS.get(self.sweep_param, self.sweep_param)

        fig, axs = plt.subplots(1, 2, figsize=(10, 4))

        # Antisqueezing
        axs[0].plot(self.x_values, self.results["antisq"], 'r')
        axs[0].set_title(f"Antisqueezing vs {x_label}")
        axs[0].set_xlabel(x_label)
        axs[0].set_ylabel("Variance [dB]")
        axs[0].set_ylim((0, np.max(self.results["antisq"]) + 0.5))
        axs[0].grid(True)

        # Schmidt
        axs[1].plot(self.x_values, self.results["schmidt"], 'b')
        axs[1].set_title(f"Schmidt Number vs {x_label}")
        axs[1].set_xlabel(x_label)
        axs[1].set_ylabel("Schmidt Number")
        axs[1].grid(True)

        plt.tight_layout()
        plt.show()




