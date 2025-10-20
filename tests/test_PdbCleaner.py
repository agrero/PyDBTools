import pytest
import pandas as pd
from unittest.mock import MagicMock
from biopandas.pdb import PandasPdb
from src.PdbCleaner import PdbCleaner # Assumes PdbCleaner class is in PdbCleaner.py

# --- Mock Data ---

# This mock data is designed to test scenarios for the residue name 'HET' 
# with an expected correct length of 2 atoms.

MOCK_ATOM_DATA = {
    # 10 atoms total for calculation
    'atom_number': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 
    'residue_name': ['HET', 'HET', 'HET', 'HET', 'HET', 'HET', 'HET', 'HET', 'PRO', 'PRO'],
    'residue_number': [
        10, 10,       # HET 10: 2 atoms (Correct)
        20,           # HET 20: 1 atom (Bad - too short)
        30, 30, 30,   # HET 30: 3 atoms (Bad - too long)
        40, 40,       # HET 40: 2 atoms (Correct)
        50, 50        # PRO 50: 2 atoms (Ignored, different residue_name)
    ]
}

# --- Fixtures for Setup ---

@pytest.fixture
def mock_pdb_cleaner_instance():
    """Provides a basic PdbCleaner instance for calling methods."""
    # The parameters don't strictly matter here, as we only call the methods
    # (like get_bad_residues) and pass the mock PDB object explicitly.
    return PdbCleaner(MagicMock(), 'HET', 2) 

@pytest.fixture
def mock_pandaspdb():
    """Creates a mock PandasPdb object with the structured DataFrame."""
    mock_pdb = MagicMock(spec=PandasPdb)
    # The PdbCleaner class accesses the DataFrame via pdb.df['ATOM']
    mock_pdb.df = {
        'ATOM': pd.DataFrame(MOCK_ATOM_DATA)
    }
    return mock_pdb

# --- Test get_bad_residues method ---

def test_get_bad_residues_identifies_incorrect_lengths(mock_pdb_cleaner_instance, mock_pandaspdb):
    """
    1. Tests that get_bad_residues correctly identifies residue numbers 
    with atom counts not equal to the expected length (2 atoms).
    (Residues 20 and 30 should be identified as bad)
    """
    pdb = mock_pandaspdb
    res_name = 'HET'
    res_length = 2
    
    # Expected bad residues are 20 (1 atom) and 30 (3 atoms).
    expected_bad_nos = [20, 30]

    bad_residues = mock_pdb_cleaner_instance.get_bad_residues(pdb, res_name, res_length)

    # Use set comparison for order-agnostic checking
    assert set(bad_residues) == set(expected_bad_nos)
    assert isinstance(bad_residues, list)

def test_get_bad_residues_with_all_correct_length(mock_pdb_cleaner_instance):
    """
    1. Tests that an empty list is returned when all specified residues 
    have the correct length.
    """
    data_correct = {
        'atom_number': [1, 2, 3, 4, 5, 6],
        'residue_name': ['HET', 'HET', 'HET', 'HET', 'HET', 'HET'],
        'residue_number': [10, 10, 20, 20, 30, 30]
    }
    mock_pdb_correct = MagicMock(spec=PandasPdb)
    mock_pdb_correct.df = {'ATOM': pd.DataFrame(data_correct)}
    
    expected_bad_nos = []
    bad_residues = mock_pdb_cleaner_instance.get_bad_residues(mock_pdb_correct, 'HET', 2)
    
    assert bad_residues == expected_bad_nos
    
def test_get_bad_residues_with_no_target_residue(mock_pdb_cleaner_instance, mock_pandaspdb):
    """
    1. Tests the scenario where the target residue name doesn't exist. 
    The count should be empty, returning an empty list.
    """
    pdb = mock_pandaspdb
    res_name = 'ALA' # Doesn't exist in mock data
    res_length = 5
    
    bad_residues = mock_pdb_cleaner_instance.get_bad_residues(pdb, res_name, res_length)
    assert bad_residues == []


# --- Test remove_residues method ---

def test_remove_residues_removes_data_and_reindexes(mock_pdb_cleaner_instance, mock_pandaspdb):
    """
    2. Tests that specified residues are removed and the 'atom_number' 
    column is correctly re-indexed starting at 1.
    """
    pdb = mock_pandaspdb
    # We remove the bad residues (20 and 30)
    residue_nos_to_remove = [20, 30] 

    cleaned_df = mock_pdb_cleaner_instance.remove_residues(pdb, residue_nos_to_remove)

    # Original data had 10 atoms. Residues 20 (1 atom) and 30 (3 atoms) were removed (4 total).
    # Expected final count = 10 - 4 = 6
    assert cleaned_df.shape[0] == 6 
    
    # Verification that removed residues are gone
    assert 20 not in cleaned_df['residue_number'].values
    assert 30 not in cleaned_df['residue_number'].values
    
    # Verification of correct re-indexing: Should be [1, 2, 3, 4, 5, 6]
    expected_atom_numbers = list(range(1, 7)) 
    assert cleaned_df['atom_number'].tolist() == expected_atom_numbers

def test_remove_residues_with_empty_list(mock_pdb_cleaner_instance, mock_pandaspdb):
    """
    2. Tests that nothing is changed if the list of residues to remove is empty.
    """
    pdb = mock_pandaspdb
    original_df = pdb.df['ATOM'].copy()
    
    cleaned_df = mock_pdb_cleaner_instance.remove_residues(pdb, [])
    
    # Check that the shape and content remain the same
    assert cleaned_df.shape[0] == original_df.shape[0]
    assert cleaned_df['atom_number'].tolist() == original_df['atom_number'].tolist()


# --- Test PdbCleaner.__init__ (Constructor) ---

def test_pdbcleaner_init_performs_full_cleaning_workflow(mock_pandaspdb):
    """
    3. Tests the constructor's full workflow: finding bad residues (20, 30) 
    and removing them, then storing the cleaned data in self.atom.
    """
    pdb = mock_pandaspdb
    res_name = 'HET'
    res_length = 2

    # Initialize the cleaner, which triggers the cleaning process
    cleaner = PdbCleaner(pdb, res_name, res_length)

    # Verification of the final cleaned DataFrame shape (Expected 6 atoms remaining)
    assert cleaner.atom.shape[0] == 6 

    # Verification that bad residues were removed
    assert 20 not in cleaner.atom['residue_number'].values
    assert 30 not in cleaner.atom['residue_number'].values
    
    # Verification of correct re-indexing in the final 'atom' attribute
    # Expected: [1, 2, 3, 4, 5, 6]
    expected_atom_numbers = list(range(1, 7))
    assert cleaner.atom['atom_number'].tolist() == expected_atom_numbers
