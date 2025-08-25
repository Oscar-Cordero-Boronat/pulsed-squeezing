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

class PulsedSqueezingVisualizer:
    """
    Visualizer for pulsed squeezing simulations with various pulse shapes.
    """
    def __init__(self, squeezing_class):
        """
        Parameters
        ----------
        squeezing_class : class
            Class implementing the pulsed squeezing simulation.
        """
        self.squeezing_class = squeezing_class

    def _initialize_sim(self, pump_power, simulation_time, N_points,
                        R_s, R_p, L_s, L_p, tau_cav):
        """Helper to initialize the simulation."""
        return self.squeezing_class(
            pump_power=pump_power,
            simulation_time=simulation_time,
            N_points=N_points,
            R_s=R_s, R_p=R_p, L_s=L_s, L_p=L_p,
            tau_cav=tau_cav / 1000
        )
   
    def plot_gaussian(self, pump_power=1.0, simulation_time=50.0, N_points=200,
                      R_s=94.5, R_p=73.4, L_s=0.2, L_p=0.2, tau_cav=222e-3,
                      t_center=5, sigma=1, N_eigenvectors=1, noise=0):
        """Plot simulation with a Gaussian pulse."""
        self.N_eigenvectors = N_eigenvectors
        sim = self._initialize_sim(pump_power, simulation_time, N_points,
                                   R_s, R_p, L_s, L_p, tau_cav)
        sim.simulate_gaussian_pulse(t_center=t_center, sigma=sigma, noise=noise)
        self.plot_final(sim)

    def plot_square(self, pump_power=1.0, simulation_time=50.0, N_points=200,
                    R_s=94.5, R_p=73.4, L_s=0.2, L_p=0.2, tau_cav=222e-3,
                    start_pulse=3, pulse_length=5, N_eigenvectors=1):
        """Plot simulation with a square pulse."""
        self.N_eigenvectors = N_eigenvectors
        sim = self._initialize_sim(pump_power, simulation_time, N_points,
                                   R_s, R_p, L_s, L_p, tau_cav)
        sim.simulate_square_pulse(start_pulse=start_pulse, pulse_length=pulse_length)
        self.plot_final(sim)

    def plot_trapezoid(self, pump_power=1.0, simulation_time=50.0, N_points=200,
                       R_s=94.5, R_p=73.4, L_s=0.2, L_p=0.2, tau_cav=222e-3,
                       t_start=3, t_rise=2, t_plateau=3, t_fall=2,
                       N_eigenvectors=1, noise=0):
        """Plot simulation with a trapezoidal pulse."""
        self.N_eigenvectors = N_eigenvectors
        sim = self._initialize_sim(pump_power, simulation_time, N_points,
                                   R_s, R_p, L_s, L_p, tau_cav)
        sim.simulate_trapezoid_pulse(
            t_start=t_start, t_rise=t_rise, t_plateau=t_plateau, t_fall=t_fall, noise=noise
        )
        self.plot_final(sim)

    def plot_custom(self, pump_power=1.0, R_s=94.5, R_p=73.4, L_s=0.2, L_p=0.2,
                    tau_cav=222e-3, N_eigenvectors=1):
        """Plot simulation with a user-defined custom pulse."""
        self.N_eigenvectors = N_eigenvectors
        sim = self.squeezing_class(
            pump_power=pump_power,
            simulation_time=self.t[-1],
            N_points=len(self.custom_pulse),
            R_s=R_s, R_p=R_p, L_s=L_s, L_p=L_p,
            tau_cav=tau_cav / 1000
        )
        sim.simulate_custom_pulse(self.custom_pulse)
        self.plot_final(sim)

    def plot_final(self, sim):
        """Plot the final results including beta, eigenmodes, Schmidt numbers, and N-matrix."""
        fig, axs = plt.subplots(2, 2, figsize=(12, 9))
        axs = axs.flatten()

        # Beta and input pulse
        axs[0].plot(sim.t, sim.beta * sim.pump_power / sim.betamax, label=r"$\beta(t)$")
        axs[0].plot(sim.t, sim.input_pulse, label=r"$\hat{B}_{\text{in}}$")
        axs[0].set_xlabel("Time [ns]")
        axs[0].legend()
        axs[0].grid(True)

        # Eigenvectors
        for i in range(self.N_eigenvectors):
            idx = np.argmax(np.abs(sim.eigenvectors[:, -i-1]) > 0.2 * sim.dt)
            if sim.eigenvectors[idx, -i-1] < 0:
                sim.eigenvectors[:, -i-1] *= -1
            axs[1].plot(sim.t, sim.eigenvectors[:, -i-1])
        axs[1].set_title("Eigenmodes")
        axs[1].set_xlim([0, sim.simulation_time])
        axs[1].set_xlabel("Time [ns]")
        axs[1].grid(True)

        # Eigenvalues (Schmidt numbers)
        axs[2].semilogy(sim.eigenvalues[::-1], color='blue')
        axs[2].set_xlim([0, len(sim.eigenvalues)-1])
        axs[2].set_xlabel("Schmidt Mode")
        axs[2].set_ylabel("Eigenvalue")
        axs[2].set_title(f"Schmidt Number = {sim.schmidt:.3f}\nAntisqueezing = {sim.antisqueezing:.3f} dB")

        # N-matrix
        axs[3].matshow(sim.N, origin='lower', extent=[sim.t[0], sim.t[-1], sim.t[0], sim.t[-1]])
        axs[3].xaxis.set_ticks_position("bottom")
        axs[3].set_xticks(np.arange(0, sim.simulation_time+1, 10))
        axs[3].set_yticks(np.arange(0, sim.simulation_time+1, 10))
        axs[3].set_xlabel(r"$t_1$ [ns]")
        axs[3].set_ylabel(r"$t_2$ [ns]")
        axs[3].set_title(r"$N(t_1, t_2)$")

        plt.tight_layout()

    def interact_trapezoidal_pulse(self):
        interact(self.plot_trapezoid,
                 pump_power=widgets.FloatSlider(min=0.1, max=5.0, step=0.1, value=1.0,
                                                description="Pump Power", 
                                                style={'description_width': '200px'},
                                                layout=widgets.Layout(width='450px')),
                 simulation_time=widgets.FloatSlider(min=10, max=200, step=1, value=50.0,
                                                    description="Simulation Time [ns]",
                                                    style={'description_width': '200px'},
                                                    layout=widgets.Layout(width='450px')),
                 N_points=widgets.IntSlider(min=100, max=10000, step=100, value=200,
                                            description="Simulation Points",
                                            style={'description_width': '200px'},
                                            layout=widgets.Layout(width='450px')),
                 R_s=widgets.FloatSlider(min=50, max=99.9, step=0.1, value=94.5,
                                         description="Signal Mirror Reflectivity [%]",
                                         style={'description_width': '200px'},
                                         layout=widgets.Layout(width='450px')),
                 R_p=widgets.FloatSlider(min=0, max=99.9, step=0.1, value=73.4,
                                         description="Pump Mirror Reflectivity [%]",
                                         style={'description_width': '200px'},
                                         layout=widgets.Layout(width='450px')),
                 L_s=widgets.FloatSlider(min=0.0, max=1.0, step=0.01, value=0.2,
                                         description="Signal Intra-cavity Loss [%]",
                                         style={'description_width': '200px'},
                                         layout=widgets.Layout(width='450px')),
                 L_p=widgets.FloatSlider(min=0.0, max=10.0, step=0.01, value=0.2,
                                         description="Pump Intra-cavity Loss [%]",
                                         style={'description_width': '200px'},
                                         layout=widgets.Layout(width='450px')),
                 tau_cav=widgets.FloatSlider(min=100, max=500, step=1, value=222,
                                             description="Cavity Round Trip [ps]",
                                             style={'description_width': '200px'},
                                             layout=widgets.Layout(width='450px')),
                 t_start=widgets.FloatSlider(min=0.0, max=20.0, step=0.1, value=3.0,
                                             description="Start Pulse [ns]",
                                             style={'description_width': '200px'},
                                             layout=widgets.Layout(width='450px')),
                 t_rise=widgets.FloatSlider(min=0.0, max=20.0, step=0.1, value=3.0,
                                            description="Rise Time [ns]",
                                            style={'description_width': '200px'},
                                            layout=widgets.Layout(width='450px')),
                 t_plateau=widgets.FloatSlider(min=0.0, max=200.0, step=0.1, value=3.0,
                                               description="Plateau Time [ns]",
                                               style={'description_width': '200px'},
                                               layout=widgets.Layout(width='450px')),
                 t_fall=widgets.FloatSlider(min=0.0, max=20.0, step=0.1, value=3.0,
                                            description="Fall Time [ns]",
                                            style={'description_width': '200px'},
                                            layout=widgets.Layout(width='450px')),
                 N_eigenvectors=widgets.IntSlider(min=1, max=10, step=1, value=1,
                                                  description="Eigenvectors Displayed",
                                                  style={'description_width': '200px'},
                                                  layout=widgets.Layout(width='450px')),
                 noise=widgets.FloatSlider(min=0, max=0.1, step=0.01, value=0,
                                           description="Gaussian Noise",
                                           style={'description_width': '200px'},
                                           layout=widgets.Layout(width='450px')))
        
    def interact_square_pulse(self):
        interact(self.plot_square,
                 pump_power=widgets.FloatSlider(min=0.1, max=5.0, step=0.1, value=1.0,
                                                description="Pump Power", 
                                                style={'description_width': '200px'},
                                                layout=widgets.Layout(width='450px')),
                 simulation_time=widgets.FloatSlider(min=10, max=200, step=1, value=50.0,
                                                    description="Simulation Time [ns]",
                                                    style={'description_width': '200px'},
                                                    layout=widgets.Layout(width='450px')),
                 N_points=widgets.IntSlider(min=100, max=10000, step=100, value=200,
                                            description="Simulation Points",
                                            style={'description_width': '200px'},
                                            layout=widgets.Layout(width='450px')),
                 R_s=widgets.FloatSlider(min=50, max=99.9, step=0.1, value=94.5,
                                         description="Signal Mirror Reflectivity [%]",
                                         style={'description_width': '200px'},
                                         layout=widgets.Layout(width='450px')),
                 R_p=widgets.FloatSlider(min=0, max=99.9, step=0.1, value=73.4,
                                         description="Pump Mirror Reflectivity [%]",
                                         style={'description_width': '200px'},
                                         layout=widgets.Layout(width='450px')),
                 L_s=widgets.FloatSlider(min=0.0, max=1.0, step=0.01, value=0.2,
                                         description="Signal Intra-cavity Loss [%]",
                                         style={'description_width': '200px'},
                                         layout=widgets.Layout(width='450px')),
                 L_p=widgets.FloatSlider(min=0.0, max=10.0, step=0.01, value=0.2,
                                         description="Pump Intra-cavity Loss [%]",
                                         style={'description_width': '200px'},
                                         layout=widgets.Layout(width='450px')),
                 tau_cav=widgets.FloatSlider(min=100, max=500, step=1, value=222,
                                             description="Cavity Round Trip [ps]",
                                             style={'description_width': '200px'},
                                             layout=widgets.Layout(width='450px')),
                 start_pulse=widgets.FloatSlider(min=0.0, max=20.0, step=0.1, value=3.0,
                                             description="Start Pulse [ns]",
                                             style={'description_width': '200px'},
                                             layout=widgets.Layout(width='450px')),
                 pulse_length=widgets.FloatSlider(min=0.0, max=20.0, step=0.1, value=5.0,
                                            description="Pulse Length [ns]",
                                            style={'description_width': '200px'},
                                            layout=widgets.Layout(width='450px')),
                 N_eigenvectors=widgets.IntSlider(min=1, max=10, step=1, value=1,
                                            description="Eigenvectors Displayed",
                                            style={'description_width': '200px'},
                                            layout=widgets.Layout(width='450px')))
        
    def interact_custom_pulse(self, t, custom_pulse):
        self.t = t
        self.custom_pulse = custom_pulse
        interact(self.plot_custom,
                 pump_power=widgets.FloatSlider(min=0.1, max=5.0, step=0.1, value=1.0,
                                                description="Pump Power", 
                                                style={'description_width': '200px'},
                                                layout=widgets.Layout(width='450px')),
                 R_s=widgets.FloatSlider(min=50, max=99.9, step=0.1, value=94.5,
                                         description="Signal Mirror Reflectivity [%]",
                                         style={'description_width': '200px'},
                                         layout=widgets.Layout(width='450px')),
                 R_p=widgets.FloatSlider(min=0, max=99.9, step=0.1, value=73.4,
                                         description="Pump Mirror Reflectivity [%]",
                                         style={'description_width': '200px'},
                                         layout=widgets.Layout(width='450px')),
                 L_s=widgets.FloatSlider(min=0.0, max=1.0, step=0.01, value=0.2,
                                         description="Signal Intra-cavity Loss [%]",
                                         style={'description_width': '200px'},
                                         layout=widgets.Layout(width='450px')),
                 L_p=widgets.FloatSlider(min=0.0, max=10.0, step=0.01, value=0.2,
                                         description="Pump Intra-cavity Loss [%]",
                                         style={'description_width': '200px'},
                                         layout=widgets.Layout(width='450px')),
                 tau_cav=widgets.FloatSlider(min=100, max=500, step=1, value=222,
                                             description="Cavity Round Trip [ps]",
                                             style={'description_width': '200px'},
                                             layout=widgets.Layout(width='450px')),
                 N_eigenvectors=widgets.IntSlider(min=1, max=10, step=1, value=1,
                                            description="Eigenvectors Displayed",
                                            style={'description_width': '200px'},
                                            layout=widgets.Layout(width='450px')))        

    def interact_gaussian_pulse(self):

        interact(self.plot_gaussian,
                 pump_power=widgets.FloatSlider(min=0.1, max=5.0, step=0.1, value=1.0,
                                                description="Pump Power", 
                                                style={'description_width': '200px'},
                                                layout=widgets.Layout(width='450px')),
                 simulation_time=widgets.FloatSlider(min=10, max=200, step=1, value=50.0,
                                                    description="Simulation Time [ns]",
                                                    style={'description_width': '200px'},
                                                    layout=widgets.Layout(width='450px')),
                 N_points=widgets.IntSlider(min=100, max=10000, step=100, value=200,
                                            description="Simulation Points",
                                            style={'description_width': '200px'},
                                            layout=widgets.Layout(width='450px')),
                 R_s=widgets.FloatSlider(min=50, max=99.9, step=0.1, value=94.5,
                                         description="Signal Mirror Reflectivity [%]",
                                         style={'description_width': '200px'},
                                         layout=widgets.Layout(width='450px')),
                 R_p=widgets.FloatSlider(min=0, max=99.9, step=0.1, value=73.4,
                                         description="Pump Mirror Reflectivity [%]",
                                         style={'description_width': '200px'},
                                         layout=widgets.Layout(width='450px')),
                 L_s=widgets.FloatSlider(min=0.0, max=1.0, step=0.01, value=0.2,
                                         description="Signal Intra-cavity Loss [%]",
                                         style={'description_width': '200px'},
                                         layout=widgets.Layout(width='450px')),
                 L_p=widgets.FloatSlider(min=0.0, max=10.0, step=0.01, value=0.2,
                                         description="Pump Intra-cavity Loss [%]",
                                         style={'description_width': '200px'},
                                         layout=widgets.Layout(width='450px')),
                 tau_cav=widgets.FloatSlider(min=100, max=500, step=1, value=222,
                                             description="Cavity Round Trip [ps]",
                                             style={'description_width': '200px'},
                                             layout=widgets.Layout(width='450px')),
                 t_center=widgets.FloatSlider(min=0.0, max=20.0, step=0.1, value=3.0,
                                             description="Center Pulse [ns]",
                                             style={'description_width': '200px'},
                                             layout=widgets.Layout(width='450px')),
                 sigma=widgets.FloatSlider(min=0.0, max=20.0, step=0.1, value=2.0,
                                            description="Gaussian STD [ns]",
                                            style={'description_width': '200px'},
                                            layout=widgets.Layout(width='450px')),
                 N_eigenvectors=widgets.IntSlider(min=1, max=10, step=1, value=1,
                                            description="Eigenvectors Displayed",
                                            style={'description_width': '200px'},
                                            layout=widgets.Layout(width='450px')),
                 noise=widgets.FloatSlider(min=0, max=0.1, step=0.01, value=0,
                                           description="Gaussian Noise",
                                           style={'description_width': '200px'},
                                           layout=widgets.Layout(width='450px')))     
        
        

