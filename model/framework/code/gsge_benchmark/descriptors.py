"""
Descriptor calculation utilities for molecular structures.

Provides:
- CalculateDescriptors: Main descriptor calculation class
- Helper functions for RDKit and Mordred descriptor calculation
- Conformer generation utilities
"""

import os
from tqdm import tqdm
from rdkit import Chem
from rdkit.Chem import AllChem
import yaml
import pandas as pd
from typing import List, Union
from rdkit.ML.Descriptors import MoleculeDescriptors
from mordred import Calculator, descriptors


class CalculateDescriptors:
    """
    Calculate and normalize molecular descriptors for peptides.

    Supports RDKit 2D descriptors, Mordred 2D descriptors, and Mordred 3D descriptors
    (from conformers).
    """

    def __init__(
        self,
        rdkit_desc: List[str] = None,
        mordred_2d_desc: List[str] = None,
        mordred_3d_desc: List[str] = None,
        order: List[str] = None,
        mean_values: dict = None,
        std_values: dict = None,
        yaml_config_path: str = None,
    ):
        # Load config from YAML if provided
        self.config = {}
        if isinstance(yaml_config_path, str):
            with open(yaml_config_path, 'r') as f:
                self.config = yaml.safe_load(f)

        # Use config values or defaults
        self.rdkit_desc = rdkit_desc or self.config.get("rdkit_desc", [])
        self.mordred_2d_desc = mordred_2d_desc or self.config.get("mordred_2d_desc", [])
        self.mordred_3d_desc = mordred_3d_desc or self.config.get("mordred_3d_desc", [])
        self.order = order or self.config.get("order", [])

        self.mean_values = mean_values or self.config.get("desc_mean", {})
        self.std_values = std_values or self.config.get("desc_std", {})

    def __call__(self, input: Union[pd.DataFrame, List[str]], apply_z_scale=True) -> pd.DataFrame:
        if isinstance(input, pd.DataFrame):
            smiles_list = input["SMILES"].tolist()
        elif isinstance(input, list):
            smiles_list = input
        else:
            raise ValueError("Input must be a DataFrame or list of SMILES strings")

        # Compute descriptors
        df_rdkit = calc_rdkit_descriptors(smiles_list, descs=self.rdkit_desc)
        df_2d_mordred = calc_mordred_2Ddescriptors(smiles_list, descs=self.mordred_2d_desc)
        conf_mols = [Chem.RemoveHs(generate_conformer(smi)) for smi in tqdm(smiles_list)]
        df_3d_mordred = calc_mordred_3Ddescriptors(conf_mols, descs=self.mordred_3d_desc)

        # Merge descriptors
        df = pd.concat([df_3d_mordred, df_2d_mordred, df_rdkit], axis=1)

        # Apply Z-score normalization if mean/std available
        if apply_z_scale:
            applied = []
            skipped = []

            for col in df.columns:
                if col in self.mean_values and col in self.std_values:
                    df[col] = (df[col] - self.mean_values[col]) / self.std_values[col]
                    applied.append(col)
                else:
                    if col in self.order:
                        skipped.append(col)

            # Optional: record order for later reference
            self.applied_zscore_columns = applied

            if skipped:
                print(f"Warning: Z-score not applied to the following columns (missing mean/std): {skipped}")
            print(f'applied z-scale to {applied}')

        # Return only ordered columns
        return df[self.order]

    def calc_and_store(
        self,
        input: Union[pd.DataFrame, List[str]],
        IDs=None,
        base_dir='',
        path_rdkit_desc='rdkit_desc.csv',
        path_2dmordred_desc='2dmordred_desc.csv',
        path_conformer='conformer_mols.sdf',
        path_3dmordred_desc='3dmordred_desc.csv',
        path_merged_df='descriptors_merged.csv',
        id_col='ID',
        smiles_col='SMILES',
        apply_z_scale=True,
        add_id_col=True
    ):
        """
        Calculate descriptors and store intermediate files.

        Args:
            input: DataFrame or list of SMILES strings
            IDs: Optional list of identifiers
            base_dir: Base directory for output files
            path_rdkit_desc: Path for RDKit descriptors CSV
            path_2dmordred_desc: Path for Mordred 2D descriptors CSV
            path_conformer: Path for conformer SDF file
            path_3dmordred_desc: Path for Mordred 3D descriptors CSV
            path_merged_df: Path for merged descriptors CSV
            id_col: Column name for IDs
            smiles_col: Column name for SMILES
            apply_z_scale: Apply z-score normalization
            add_id_col: Add ID column to output

        Returns:
            DataFrame with descriptors in specified order
        """
        if isinstance(input, pd.DataFrame):
            smiles_list = input[smiles_col].tolist()
            df = input
        elif isinstance(input, list):
            smiles_list = input
            df = pd.DataFrame({smiles_col: input, id_col: IDs})
        else:
            raise ValueError("Input must be a DataFrame or list of SMILES strings")

        calc_rdkit_descriptors(smiles_list, descs=self.rdkit_desc, file_path=f'{base_dir}{path_rdkit_desc}')
        calc_mordred_2Ddescriptors(smiles_list, descs=self.mordred_2d_desc, file_path=f'{base_dir}{path_2dmordred_desc}')
        generate_peptide_conformation(df, file_path=f'{base_dir}{path_conformer}', id_col=id_col, smiles_col=smiles_col)
        conf_mols = Chem.SDMolSupplier(f'{base_dir}{path_conformer}')
        calc_mordred_3Ddescriptors(conf_mols, descs=self.mordred_3d_desc, file_path=f'{base_dir}{path_3dmordred_desc}')

        df_rdkit = pd.read_csv(f'{base_dir}{path_rdkit_desc}')
        df_2d_mordred = pd.read_csv(f'{base_dir}{path_2dmordred_desc}')
        df_3d_mordred = pd.read_csv(f'{base_dir}{path_3dmordred_desc}')

        # Merge descriptors
        df_ = pd.concat([df_3d_mordred, df_2d_mordred, df_rdkit], axis=1)

        if add_id_col == True:
            df_[id_col] = df[id_col]

        # Apply Z-score normalization if mean/std available
        if apply_z_scale:
            applied = []
            skipped = []

            for col in df_.columns:
                if col in self.mean_values and col in self.std_values:
                    df_[col] = (df_[col] - self.mean_values[col]) / self.std_values[col]
                    applied.append(col)
                else:
                    if col in self.order:
                        skipped.append(col)

            # Optional: record order for later reference
            self.applied_zscore_columns = applied

            if skipped:
                print(f"Warning: Z-score not applied to the following columns (missing mean/std): {skipped}")
            print(f'applied z-scale to {applied}')

        df_.to_csv(f'{base_dir}{path_merged_df}')

        # Return only ordered columns
        return df_[self.order]


def generate_peptide_conformation(
    df,
    file_path,
    maxAttempts=1000000,
    ff='UFF',
    smiles_col='SMILES',
    id_col='ID'
):
    """
    Generate 3D conformations for peptides and save to SDF file.

    Args:
        df: DataFrame with SMILES and IDs
        file_path: Path to output SDF file
        maxAttempts: Max conformer generation attempts
        ff: Force field ('UFF')
        smiles_col: Column name for SMILES
        id_col: Column name for IDs
    """
    if not os.path.exists(file_path):

        writer = Chem.SDWriter(file_path)

        smiles = df[smiles_col].to_list()
        id = df[id_col].to_list()

        for i in tqdm(range(len(df))):
            smi = smiles[i]
            mol = generate_conformer(smi, maxAttempts=maxAttempts, ff=ff)
            mol.SetProp("_Name", str(id[i]))
            writer.write(mol)

        writer.close()

    else:
        print('Peptide conformations already exists.')


def generate_conformer(smi: str, maxAttempts: int = 100000, ff: str = 'UFF') -> Chem.Mol:
    """
    Generate single 3D conformer for a SMILES string.

    Args:
        smi: SMILES string
        maxAttempts: Max conformer generation attempts
        ff: Force field ('UFF')

    Returns:
        RDKit molecule with 3D coordinates (hydrogens removed)

    Note:
        Hydrogens are added for conformer generation but removed before
        returning to match Li et al. 2024 methodology.
    """
    # Step 1: Create molecule and add hydrogens
    mol = Chem.MolFromSmiles(smi)
    mol = Chem.AddHs(mol)

    # Step 2: Generate conformer
    AllChem.EmbedMolecule(mol,
                          maxAttempts=maxAttempts,
                          useMacrocycleTorsions=True)

    # Step 3: Optimize with force field
    if ff == 'UFF':
        AllChem.UFFOptimizeMolecule(mol)

    # Remove Hs has same result as saving and loading SD
    mol_noH = Chem.RemoveHs(mol)
    return mol_noH


def calc_rdkit_descriptors(
    smiles_list: list,
    descs: list = ["MolLogP", "fr_Al_OH"],
    file_path=None,
    recalc: bool = False
):
    """
    Calculate RDKit 2D descriptors.

    Args:
        smiles_list: List of SMILES strings
        descs: List of descriptor names
        file_path: Optional path to save CSV
        recalc: Force recalculation even if file exists

    Returns:
        DataFrame with descriptors (if file_path=None)
    """
    if file_path is not None:
        if os.path.exists(file_path) and recalc is False:
            print("File already exits.")
            return

    desc_calc = MoleculeDescriptors.MolecularDescriptorCalculator(descs)
    df_desc = pd.DataFrame([_calc_rdkit_desc(smi=smi, desc_calc=desc_calc) for smi in tqdm(smiles_list)])
    df_desc.columns = descs

    if file_path is not None:
        df_desc.to_csv(file_path, index=False)
    else:
        return df_desc


def _calc_rdkit_desc(smi, desc_calc=None, descs_names=None):
    """Helper for calculating RDKit descriptors for single molecule."""
    if desc_calc is None and descs_names is not None:
        desc_calc = MoleculeDescriptors.MolecularDescriptorCalculator(descs_names)
    elif desc_calc is None and descs_names is None:
        raise ValueError('Must provide either type "MoleculeDescriptors.MolecularDescriptorCalculator" or desc names example: ["MolLogP", "fr_Al_OH"]')

    return desc_calc.CalcDescriptors(Chem.AddHs(Chem.MolFromSmiles(smi)))


def calc_mordred_2Ddescriptors(
    smiles_list: list,
    descs: list = ['VSA_EState9'],
    file_path=None,
    recalc: bool = False
):
    """
    Calculate Mordred 2D descriptors.

    Args:
        smiles_list: List of SMILES strings
        descs: List of descriptor names
        file_path: Optional path to save CSV
        recalc: Force recalculation even if file exists

    Returns:
        DataFrame with descriptors (if file_path=None)
    """
    if file_path is not None:
        if os.path.exists(file_path) and recalc is False:
            print("File already exits.")
            return

    mols = [Chem.AddHs(Chem.MolFromSmiles(smi)) for smi in smiles_list]
    my_desc_names = descs
    my_descs = []
    # NOTE: ignore_3D=True
    calc_dummy = Calculator(descriptors, ignore_3D=True)
    for i, desc in enumerate(calc_dummy.descriptors):
        if desc.__str__() in my_desc_names:
            my_descs.append(desc)
    calc = Calculator(my_descs, ignore_3D=True)
    df_mordred = calc.pandas(mols)

    if file_path is not None:
        df_mordred.to_csv(file_path, index=False)
    else:
        return df_mordred


def calc_mordred_3Ddescriptors(
    mols: list,
    descs: list = ['FNSA2', 'FNSA4', 'FNSA5', 'RNCS'],
    file_path=None,
    recalc: bool = False
):
    """
    Calculate Mordred 3D descriptors.

    Args:
        mols: List of RDKit molecules with 3D coordinates
        descs: List of descriptor names
        file_path: Optional path to save CSV
        recalc: Force recalculation even if file exists

    Returns:
        DataFrame with descriptors (if file_path=None)
    """
    if file_path is not None:
        if os.path.exists(file_path) and recalc is False:
            print("File already exits.")
            return

    my_desc_names = descs
    my_descs = []
    # NOTE: ignore_3D=False
    calc_dummy = Calculator(descriptors, ignore_3D=False)
    for i, desc in enumerate(calc_dummy.descriptors):
        if desc.__str__() in my_desc_names:
            my_descs.append(desc)
    calc = Calculator(my_descs, ignore_3D=False)

    df_mordred = calc.pandas(mols)

    if file_path is not None:
        df_mordred.to_csv(file_path, index=False)
    else:
        return df_mordred
