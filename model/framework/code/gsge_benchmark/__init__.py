"""
GSGE-CycPeptMP Benchmarking Package

A self-contained benchmarking codebase for cyclic peptide membrane permeability
prediction using graph-based and sequence-based models with GSGE (Graph-based
Substructure Generation and Encoding).

This package provides:
- Model implementations (GCN, MLP, xLSTM, Transformer, LSTM, AttentiveFP)
- Data loading and preprocessing utilities
- Training loops with PyTorch
- Inference pipelines
- Descriptor calculation utilities
- BPE tokenization for sequence models
"""

__version__ = "0.1.0"
__author__ = "Bola Khalil & Jasper Durinck"
__maintainer_email__ = "b.a.a.khalil@lacdr.leidenuniv.nl"
__license__ = "MIT"
__url__ = "https://github.com/CDDLeiden/GSGE-CycPeptMP-Benchmarking"
