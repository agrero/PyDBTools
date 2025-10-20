from biopandas.pdb import PandasPdb
import pandas as pd

class _PdbCleaner:
    def _group_by_res(self, pdb:PandasPdb, res_name:str) -> pd.api.typing.DataFrameGroupBy:

        # make mask for specific residue
        res_mask = pdb.df['ATOM']['residue_name'] == res_name
        
        # return masked and grouped residue
        return pdb.df['ATOM'][res_mask].groupby('residue_number')
        
    def _count_residues(self, grouping:pd.api.typing.DataFrameGroupBy, res_length:int) -> list[int]:
        # count the groupings instances and trim to residue_name
        group_count = grouping.count()['residue_name']

        # filter for incorrectly lengthed residues
        group_count = group_count[group_count != res_length]

        return group_count.index.tolist()

    
class PdbCleaner(_PdbCleaner):
    def __init__(self, pdb:PandasPdb, residue_name:str, residue_length:int):
        
        # can be used to overwrite the data in a pandas pdb
        self.atom = self.remove_residues(
            pdb, self.get_bad_residues(pdb, residue_name, residue_length)
        )

         
    def get_bad_residues(self, pdb:PandasPdb, res_name:str, res_length:int) -> list[int]:
        """
        Get incorrectly lengthed residues from a Pandas Dataframe
            - currently only works for ATOM residues
            - in the future it will iterate over all residue types

        pdb: a PandasPdb object from the biopandas package 

        res_name: specific residue name you want to check

        res_length: the normal length of the residue (in number of atoms)

        Returns: a list of integers representing the residue_number 
        (from the pdb) of which are incorrectly sized. 
        """

        # make residue mask

        res_group = self._group_by_res(pdb, res_name)

        # count residues and check which aren't the correct size

        return self._count_residues(res_group, res_length)
    
    def remove_residues(self, pdb:PandasPdb, residue_nos:list[int]) -> pd.DataFrame:
        
        data = pdb.df['ATOM']

        to_remove = data['residue_number'].isin(residue_nos)

        data = data.drop(data[to_remove].index.tolist(), axis=0, inplace=False)

        # re-add in atom_number

        data['atom_number'] = [i for i in range(1, data.shape[0]+1)]

        return data
