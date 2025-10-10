from torch.utils.data import Dataset
import torch
import h5py
import numpy as np


class JetDatasetHDF5(Dataset):
    def __init__(self, hdf5_path):

        self.file = h5py.File(hdf5_path, 'r')
        self.features = self.file['features']                    # (N, seq_len, feat_dim)
        self.labels = self.file['labels']                        # (N,)
        self.pt_genjets = self.file['pt_genjet']                 # (N,)
        self.genvtx = self.file['genvtx']                        # (N,)
        self.charge_genjets = self.file['charge_genjet']         # (N,)

    def __len__(self):
        return self.features.shape[0]

    def __getitem__(self, idx):
        return {
            'features': torch.tensor(self.features[idx], dtype=torch.float32),
            'label': torch.tensor(self.labels[idx], dtype=torch.long),
            'pt_genjet': torch.tensor(self.pt_genjets[idx], dtype=torch.float32),
            'genvtx': torch.tensor(self.genvtx[idx], dtype=torch.float32),
            'charge_genjet': torch.tensor(self.charge_genjets[idx], dtype=torch.float32)
        }


class JetDatasetHDF5Test(Dataset):
    def __init__(self, hdf5_path):
        self.file = h5py.File(hdf5_path, 'r')
        self.features = self.file['features']             # (N, seq_len, feat_dim)
        self.labels = self.file['labels']                 # (N,)
        self.pt_jets = self.file['pt_jet']                # (N,)
        self.eta_jets = self.file['eta_jet']              # (N,)
        self.pt_genjets = self.file['pt_genjet']          # (N,)
        self.eta_genjets = self.file['eta_genjet']        # (N,)
        self.file_idx= self.file['file']                  # (N,)
        self.event_idx= self.file['event_idx']            # (N,)
        self.jet_idx = self.file['jet_idx']               # (N,)       
        self.genjet_status = self.file['status_genjet']   # (N,)
        self.genvtx = self.file['genvtx']                 # (N,)
        self.charge_genjets = self.file['charge_genjet']  # (N,)

    def __len__(self):
        return self.features.shape[0]

    def __getitem__(self, idx):
        return {
            'features': torch.tensor(self.features[idx], dtype=torch.float32),
            'label': torch.tensor(self.labels[idx], dtype=torch.long),
            'pt_jet': torch.tensor(self.pt_jets[idx], dtype=torch.float32),
            'eta_jet': torch.tensor(self.eta_jets[idx], dtype=torch.float32),
            'pt_genjet': torch.tensor(self.pt_genjets[idx], dtype=torch.float32),
            'eta_genjet': torch.tensor(self.eta_genjets[idx], dtype=torch.float32),
            'file_idx': torch.tensor(self.file_idx[idx], dtype=torch.int32),
            'event_idx': torch.tensor(self.event_idx[idx], dtype=torch.int32),
            'jet_idx': torch.tensor(self.jet_idx[idx], dtype=torch.int32),
            'status_genjet': torch.tensor(self.genjet_status[idx], dtype=torch.float32),
            'genvtx': torch.tensor(self.genvtx[idx], dtype=torch.float32),
            'charge_genjet': torch.tensor(self.charge_genjets[idx], dtype=torch.float32)
        }





        