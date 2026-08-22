"""Leaky Integrate-and-Fire neuron simulation package."""

from .lif_neuron import LIFParameters, SimulationResult, simulate_lif

__all__ = ["LIFParameters", "SimulationResult", "simulate_lif"]
