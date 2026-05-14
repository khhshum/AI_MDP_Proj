# Import required dependencies
import numpy as np

class Reactor:
    def __init__(self,
                 model: str,
                 effective_section: np.float64,
                 neutron_flux: np.float64,
                 core_volume: np.float64,
                 fision_energy: np.float64,
                 probabilities: dict):
        """ Constructor of the Reactor class """
        self.model             = model
        self.effective_section = effective_section
        self.neutron_flux      = neutron_flux
        self.core_volume       = core_volume
        self.fision_energy     = fision_energy
        self.probabilities     = probabilities
        self.max_power         = self.compute_max_power()
        self.k                 = self.compute_k()

    def __str__(self) -> str:
        """ Overloading of the native __str__ function to print the class instances """
        _str  = f"Model: {self.model}\n"
        _str += f"Effective section: {self.effective_section} cm^-1\n"
        _str += f"Neutron flux: {self.neutron_flux} neutrons / (cm^2 · s)\n"
        _str += f"Core volume: {self.core_volume} cm^3\n"
        _str += f"Fision energy: {self.fision_energy} J\n"
        _str += f"Max power: {self.max_power} W\n"
        _str += f"k constant: {self.k}\n"
        _str += f"Probabilities: {self.probabilities}"
        return _str

    def compute_max_power(self) -> np.float64:
        """ Computes the maximum power of a reactor based on its physical features.
        Uses Equation (1): P_max = Sigma_f * phi * V * E_f """
        return np.float64(self.effective_section * self.neutron_flux * self.core_volume * self.fision_energy)

    def compute_k(self) -> np.float64:
        """ Computes the value of the k-constant: k = -ln(1e-6 / P_max) """
        return np.float64(-np.log(1e-6 / self.max_power))

    def compute_power(self, control_bars_insertion: np.float64) -> np.float64:
        """ Computes the % of nominal power delivered by the reactor (in [0, 1])
        given the % of control-bars inserted (B in [0, 1]).
        Uses the normalized form of Equation (2): P(B) / P_max = exp(-k * B). """
        B = float(np.clip(control_bars_insertion, 0.0, 1.0))
        return np.float64(np.exp(-self.k * B))

    def compute_control_bars_insertion(self, power: np.float64) -> np.float64:
        """ Computes the % of control-bars inserted (in [0, 1]) needed to deliver
        a given % of nominal power (in [0, 1]). Inverts P/P_max = exp(-k*B) =>
        B = -ln(power) / k. The input power is clamped to avoid singularities. """
        # Clamp to a small positive lower bound to avoid log(0); 1e-6 matches the
        # asymptotic value used to derive k (P(B=1) ~ 1e-6).
        p = float(np.clip(power, 1e-6, 1.0))
        B = -np.log(p) / self.k
        return np.float64(np.clip(B, 0.0, 1.0))
