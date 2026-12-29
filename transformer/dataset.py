from torch.utils.data import Dataset
import torch
import h5py
import numpy as np
import math



class JetDatasetHDF5(Dataset):
    def __init__(self, hdf5_path, preload=True):

        self.file = h5py.File(hdf5_path, 'r')

        if preload:

            self.features       = self.file['features'][:]
            self.labels         = self.file['labels'][:]
            self.genjet_pt     = self.file['genjet_pt'][:]
            #self.genvtx         = self.file['genvtx'][:]
            self.genjet_charge = self.file['genjet_charge'][:]

            self.file.close()
            self.file = None
        else:
            self.features       = self.file['features']
            self.labels         = self.file['labels']
            self.genjet_pt     = self.file['genjet_pt']
            #self.genvtx         = self.file['genvtx']
            self.genjet_charge = self.file['genjet_charge']

        print(f"[JetDatasetHDF5] Dataset uploaded: {len(self)} examples ({'RAM' if preload else 'HDF5 directly'})")

    def __len__(self):
        return self.features.shape[0]

    def __getitem__(self, idx):
        return {
            'features':       torch.tensor(self.features[idx], dtype=torch.float32),
            'labels':          torch.tensor(self.labels[idx], dtype=torch.long),
            'genjet_pt':      torch.tensor(self.genjet_pt[idx], dtype=torch.float32),
            #'genvtx':         torch.tensor(self.genvtx[idx], dtype=torch.float32),
            'genjet_charge':  torch.tensor(self.genjet_charge[idx], dtype=torch.long)
        }

    def __del__(self):
        file = getattr(self, "file", None)
        if file is not None:
            try:
                if file.id.valid:
                    file.close()
            except Exception:
                pass




class JetDatasetHDF5Test(Dataset):
    def __init__(self, hdf5_path):
        self.file = h5py.File(hdf5_path, 'r')
        self.features = self.file['features'][:]             # (N, seq_len, feat_dim)
        self.labels = self.file['labels'][:]                 # (N,)
        self.jet_pt = self.file['jet_pt'][:]                # (N,)
        self.jet_eta = self.file['jet_eta'][:]              # (N,)
        self.jet_phi = self.file['jet_phi'][:]              # (N,)
        self.jet_mass = self.file['jet_mass'][:]              # (N,)
        self.genjet_pt = self.file['genjet_pt'][:]          # (N,)
        self.genjet_eta = self.file['genjet_eta'][:]        # (N,)
        self.genjet_phi = self.file['genjet_phi'][:]        # (N,)
        self.genjet_mass = self.file['genjet_mass'][:]        # (N,)
        self.file_id = self.file['file_id'][:]              # (N,)
        self.event_id= self.file['event_id'][:]            # (N,)
        self.cluster_ids = self.file['cluster_ids'][:]               # (N,)       
        self.genjet_status = self.file['genjet_status'][:]   # (N,)
        self.genvtx = self.file['genVtx'][:]                 # (N,)
        self.genjet_charge = self.file['genjet_charge'][:]  # (N,)
        #self.pthatmax = self.file['Pileup_pthatmax']  # (N,)

    def __len__(self):
        return self.features.shape[0]

    def __getitem__(self, idx):
        return {
            'features': torch.tensor(self.features[idx], dtype=torch.float32),
            'labels': torch.tensor(self.labels[idx], dtype=torch.long),
            'jet_pt': torch.tensor(self.jet_pt[idx], dtype=torch.float32),
            'jet_eta': torch.tensor(self.jet_eta[idx], dtype=torch.float32),
            'jet_phi': torch.tensor(self.jet_phi[idx], dtype=torch.float32),
            'jet_mass': torch.tensor(self.jet_mass[idx], dtype=torch.float32),
            'genjet_pt': torch.tensor(self.genjet_pt[idx], dtype=torch.float32),
            'genjet_eta': torch.tensor(self.genjet_eta[idx], dtype=torch.float32),
            'genjet_phi': torch.tensor(self.genjet_phi[idx], dtype=torch.float32),
            'genjet_mass': torch.tensor(self.genjet_mass[idx], dtype=torch.float32),
            'file_id': torch.tensor(self.file_id[idx], dtype=torch.long),
            'event_id': torch.tensor(self.event_id[idx], dtype=torch.long),
            'cluster_ids': torch.tensor(self.cluster_ids[idx], dtype=torch.long),
            'genjet_status': torch.tensor(self.genjet_status[idx], dtype=torch.long),
            'genvtx': torch.tensor(self.genvtx[idx], dtype=torch.float32),
            'genjet_charge': torch.tensor(self.genjet_charge[idx], dtype=torch.long),
            #'pthatmax': torch.tensor(self.pthatmax[idx], dtype=torch.float32),
        }



class JetDatasetHDF5Chunked(Dataset):
    def __init__(self, hdf5_path, chunk_size=10000):
        self.file = h5py.File(hdf5_path, 'r')

        self.features = self.file['features']
        self.labels = self.file['labels']
        self.jet_pt = self.file['jet_pt']
        self.jet_eta = self.file['jet_eta']
        self.jet_phi = self.file['jet_phi']
        self.jet_mass = self.file['jet_mass']
        self.genjet_pt = self.file['genjet_pt']
        self.genjet_eta = self.file['genjet_eta']
        self.genjet_phi = self.file['genjet_phi']
        self.genjet_mass = self.file['genjet_mass']
        self.file_id = self.file['file_id']
        self.event_id = self.file['event_id']
        self.cluster_ids = self.file['cluster_ids']
        self.genjet_status = self.file['genjet_status']
        self.genvtx = self.file['genVtx']
        self.genjet_charge = self.file['genjet_charge']
        #self.pthatmax = self.file['Pileup_pthatmax']  # (N,)

        self.chunk_size = chunk_size
        self.n_samples = self.features.shape[0]
        self.n_chunks = math.ceil(self.n_samples / chunk_size)

    def __len__(self):
        return self.n_chunks

    def __getitem__(self, idx):
        start = idx * self.chunk_size
        end = min(start + self.chunk_size, self.n_samples)

        features = torch.from_numpy(self.features[start:end]).float()

        mask_keep = (features[:, 0, 8] != 1) & (features[:, 0, 7] != 1)

        if mask_keep.sum() == 0:
            return None 

        return {
            'features': features[mask_keep],
            'labels': torch.from_numpy(self.labels[start:end])[mask_keep].long(),
            'jet_pt': torch.from_numpy(self.jet_pt[start:end])[mask_keep].float(),
            'jet_eta': torch.from_numpy(self.jet_eta[start:end])[mask_keep].float(),
            'jet_phi': torch.from_numpy(self.jet_phi[start:end])[mask_keep].float(),
            'jet_mass': torch.from_numpy(self.jet_mass[start:end])[mask_keep].float(),
            'genjet_pt': torch.from_numpy(self.genjet_pt[start:end])[mask_keep].float(),
            'genjet_eta': torch.from_numpy(self.genjet_eta[start:end])[mask_keep].float(),
            'genjet_phi': torch.from_numpy(self.genjet_phi[start:end])[mask_keep].float(),
            'genjet_mass': torch.from_numpy(self.genjet_mass[start:end])[mask_keep].float(),
            'file_id': torch.from_numpy(self.file_id[start:end])[mask_keep].long(),
            'event_id': torch.from_numpy(self.event_id[start:end])[mask_keep].long(),
            'cluster_ids': torch.from_numpy(self.cluster_ids[start:end])[mask_keep].long(),
            'genjet_status': torch.from_numpy(self.genjet_status[start:end])[mask_keep].long(),
            'genvtx': torch.from_numpy(self.genvtx[start:end])[mask_keep].float(),
            'genjet_charge': torch.from_numpy(self.genjet_charge[start:end])[mask_keep].long(),
            #'pthatmax': torch.from_numpy(self.pthatmax[start:end])[mask_keep].float(),
        }



class JetDatasetHDF5_LT(Dataset):
    def __init__(self, hdf5_path):
        self.file = h5py.File(hdf5_path, 'r')

        # Dataset base
        self.features = self.file['features']                    # (N, seq_len, feat_dim)
        self.labels = self.file['labels']                        # (N,)
        self.pt_genjets = self.file['pt_genjet']                 # (N,)
        self.genvtx = self.file['genvtx']                        # (N,)
        self.charge_genjets = self.file['charge_genjet']         # (N,)

        # --- Calcolo colonna binaria is_leading_track ---
        vz_values = self.features[:, :, 4]    # colonna vz
        mask_nonzero = (vz_values != 0)

        # matrice di zeri (stesso shape di vz_values)
        is_leading_track = np.zeros_like(vz_values, dtype=np.float32)

        # per ogni evento, 1 alla prima particella con vz != 0
        for i in range(vz_values.shape[0]):
            nonzero_idx = np.nonzero(mask_nonzero[i])[0]
            if len(nonzero_idx) > 0:
                is_leading_track[i, nonzero_idx[0]] = 1.0

        # --- Aggiungi la nuova feature al tensore principale ---
        # shape finale: (N, seq_len, feat_dim + 1)
        self.features = np.concatenate(
            [self.features, is_leading_track[..., np.newaxis]],
            axis=-1
        )

    def __len__(self):
        return self.features.shape[0]

    def __getitem__(self, idx):
        return {
            'features': torch.tensor(self.features[idx], dtype=torch.float32),
            'label': torch.tensor(self.labels[idx], dtype=torch.long),
            'pt_genjet': torch.tensor(self.pt_genjets[idx], dtype=torch.float32),
            'genvtx': torch.tensor(self.genvtx[idx], dtype=torch.float32),
            'charge_genjet': torch.tensor(self.charge_genjets[idx], dtype=torch.long)
        }

    


class JetDatasetHDF5ChunkedEleMu(Dataset):
    def __init__(self, hdf5_path, chunk_size=10000):
        self.file = h5py.File(hdf5_path, 'r')

        self.features = self.file['features']
        self.labels = self.file['labels']
        self.jet_pt = self.file['jet_pt']
        self.jet_eta = self.file['jet_eta']
        self.jet_phi = self.file['jet_phi']
        self.jet_mass = self.file['jet_mass']
        self.genjet_pt = self.file['genjet_pt']
        self.genjet_eta = self.file['genjet_eta']
        self.genjet_phi = self.file['genjet_phi']
        self.genjet_mass = self.file['genjet_mass']
        self.file_id = self.file['file_id']
        self.event_id = self.file['event_id']
        self.cluster_ids = self.file['cluster_ids']
        self.genjet_status = self.file['genjet_status']
        self.genvtx = self.file['genVtx']
        self.genjet_charge = self.file['genjet_charge']

        self.chunk_size = chunk_size
        self.n_samples = self.features.shape[0]
        self.n_chunks = math.ceil(self.n_samples / chunk_size)

    def __len__(self):
        return self.n_chunks

    def __getitem__(self, idx):
        start = idx * self.chunk_size
        end = min(start + self.chunk_size, self.n_samples)

        features = torch.from_numpy(
            self.features[start:end]
        ).float()

        return {
            'features': features,
            'labels': torch.from_numpy(
                self.labels[start:end]
            ).long(),
            'jet_pt': torch.from_numpy(
                self.jet_pt[start:end]
            ).float(),
            'jet_eta': torch.from_numpy(
                self.jet_eta[start:end]
            ).float(),
            'jet_phi': torch.from_numpy(
                self.jet_phi[start:end]
            ).float(),
            'jet_mass': torch.from_numpy(
                self.jet_mass[start:end]
            ).float(),
            'genjet_pt': torch.from_numpy(
                self.genjet_pt[start:end]
            ).float(),
            'genjet_eta': torch.from_numpy(
                self.genjet_eta[start:end]
            ).float(),
            'genjet_phi': torch.from_numpy(
                self.genjet_phi[start:end]
            ).float(),
            'genjet_mass': torch.from_numpy(
                self.genjet_mass[start:end]
            ).float(),
            'file_id': torch.from_numpy(
                self.file_id[start:end]
            ).long(),
            'event_id': torch.from_numpy(
                self.event_id[start:end]
            ).long(),
            'cluster_ids': torch.from_numpy(
                self.cluster_ids[start:end]
            ).long(),
            'genjet_status': torch.from_numpy(
                self.genjet_status[start:end]
            ).long(),
            'genvtx': torch.from_numpy(
                self.genvtx[start:end]
            ).float(),
            'genjet_charge': torch.from_numpy(
                self.genjet_charge[start:end]
            ).long(),
        }




class JetDatasetHDF5_LT_Test(Dataset):
    def __init__(self, hdf5_path):
        self.file = h5py.File(hdf5_path, 'r')

        # Dataset base
        self.features = self.file['features']             # (N, seq_len, feat_dim)
        self.labels = self.file['labels']                 # (N,)
        self.pt_jets = self.file['pt_jet']                # (N,)
        self.eta_jets = self.file['eta_jet']              # (N,)
        self.pt_genjets = self.file['pt_genjet']          # (N,)
        self.eta_genjets = self.file['eta_genjet']        # (N,)
        self.file_idx = self.file['file_idx']             # (N,)
        self.event_idx = self.file['event_idx']           # (N,)
        self.jet_idx = self.file['jet_idx']               # (N,)
        self.genjet_status = self.file['status_genjet']   # (N,)
        self.genvtx = self.file['genvtx']                 # (N,)
        self.charge_genjets = self.file['charge_genjet']  # (N,)

        # --- Calcolo colonna binaria is_leading_track ---
        vz_values = self.features[:, :, 4]    # colonna vz
        mask_nonzero = (vz_values != 0)

        # matrice di zeri (stesso shape di vz_values)
        is_leading_track = np.zeros_like(vz_values, dtype=np.float32)

        # per ogni evento, 1 alla prima particella con vz != 0
        for i in range(vz_values.shape[0]):
            nonzero_idx = np.nonzero(mask_nonzero[i])[0]
            if len(nonzero_idx) > 0:
                is_leading_track[i, nonzero_idx[0]] = 1.0

        # --- Aggiungi la nuova feature al tensore principale ---
        self.features = np.concatenate(
            [self.features, is_leading_track[..., np.newaxis]],
            axis=-1
        )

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




class JetDatasetHDF5_LTCompatible(Dataset):
    def __init__(self, hdf5_path, preload=True):
        self.file = h5py.File(hdf5_path, 'r')

        if preload:
            self.features       = self.file['features'][:]
            self.labels         = self.file['labels'][:]
            self.pt_genjets     = self.file['pt_genjet'][:]
            self.genvtx         = self.file['genvtx'][:]
            self.charge_genjets = self.file['charge_genjet'][:]
            self.file.close()
            self.file = None
        else:
            self.features       = self.file['features']
            self.labels         = self.file['labels']
            self.pt_genjets     = self.file['pt_genjet']
            self.genvtx         = self.file['genvtx']
            self.charge_genjets = self.file['charge_genjet']

        print(f"[JetDatasetHDF5] Dataset uploaded: {len(self)} examples ({'RAM' if preload else 'HDF5 directly'})")

    def __len__(self):
        return self.features.shape[0]

    def _vz_filter(self, feats, vz_tolerance=1.0):
        """
        feats: torch.Tensor di shape (16, 10)
        Restituisce feats filtrato su vz della leading track mantenendo la shape (16, 10)
        """
        vz = feats[:, 4]
        # leading track = prima particella con vz != 0
        charged_mask = vz != 0
        if charged_mask.any():
            vz_lead = vz[charged_mask][0]
            keep_mask = (vz == 0) | ((vz != 0) & (torch.abs(vz - vz_lead) < vz_tolerance))
        else:
            # Nessuna traccia carica → tieni tutto (solo neutri o padding)
            keep_mask = vz == 0

        # Seleziona e mantieni ordine
        filtered = feats[keep_mask]
        # Padding fino a 16
        n_missing = feats.shape[0] - filtered.shape[0]
        if n_missing > 0:
            pad = torch.zeros((n_missing, feats.shape[1]), dtype=feats.dtype)
            filtered = torch.cat([filtered, pad], dim=0)
        # Se per qualche motivo più lunghe (non dovrebbe succedere)
        filtered = filtered[:feats.shape[0]]
        return filtered

    def __getitem__(self, idx):
        feats = torch.tensor(self.features[idx], dtype=torch.float32)
        feats = self._vz_filter(feats)

        return {
            'features':       feats,
            'label':          torch.tensor(self.labels[idx], dtype=torch.long),
            'pt_genjet':      torch.tensor(self.pt_genjets[idx], dtype=torch.float32),
            'genvtx':         torch.tensor(self.genvtx[idx], dtype=torch.float32),
            'charge_genjet':  torch.tensor(self.charge_genjets[idx], dtype=torch.long)
        }

    def __del__(self):
        file = getattr(self, "file", None)
        if file is not None:
            try:
                if file.id.valid:
                    file.close()
            except Exception:
                pass




class JetDatasetHDF5Test_LTCompatible(Dataset):
    """
    Versione di test del dataset con filtro di compatibilità in vz con la leading track.
    Mantiene tutte le variabili cinematiche e di indice.
    """

    def __init__(self, hdf5_path):
        self.file = h5py.File(hdf5_path, 'r')

        # Carica i dataset principali
        self.features        = self.file['features']              # (N, seq_len, feat_dim)
        self.labels          = self.file['labels']                # (N,)
        self.pt_jets         = self.file['pt_jet']                # (N,)
        self.eta_jets        = self.file['eta_jet']               # (N,)
        self.phi_jets        = self.file['phi_jet']               # (N,)
        self.pt_genjets      = self.file['pt_genjet']             # (N,)
        self.eta_genjets     = self.file['eta_genjet']            # (N,)
        self.phi_genjets     = self.file['phi_genjet']            # (N,)
        self.file_idx        = self.file['file_idx']              # (N,)
        self.event_idx       = self.file['event_idx']             # (N,)
        self.jet_idx         = self.file['jet_idx']               # (N,)
        self.genjet_status   = self.file['status_genjet']         # (N,)
        self.genvtx          = self.file['genvtx']                # (N,)
        self.charge_genjets  = self.file['charge_genjet']         # (N,)

        print(f"[JetDatasetHDF5Test_LTCompatible] Loaded {len(self)} examples from {hdf5_path}")

    def __len__(self):
        return self.features.shape[0]

    def _vz_filter(self, feats, vz_tolerance=1.0):
        """
        feats: torch.Tensor di shape (16, 10)
        Restituisce feats filtrato su vz della leading track mantenendo la shape (16, 10)
        """
        vz = feats[:, 4]
        pt = feats[:, 0]
        non_padding_mask = pt > 0  # Esclude padding

        charged_mask = (vz != 0) & non_padding_mask
        if charged_mask.any():
            vz_lead = vz[charged_mask][0]
            keep_mask = (
                ((vz != 0) & (torch.abs(vz - vz_lead) < vz_tolerance)) |
                ((vz == 0) & non_padding_mask)
            )
        else:
            # Nessuna traccia carica → tieni solo neutri reali
            keep_mask = (vz == 0) & non_padding_mask

        filtered = feats[keep_mask]

        # Padding fino a 16 particelle
        n_missing = feats.shape[0] - filtered.shape[0]
        if n_missing > 0:
            pad = torch.zeros((n_missing, feats.shape[1]), dtype=feats.dtype)
            filtered = torch.cat([filtered, pad], dim=0)
        return filtered[:feats.shape[0]]

    def __getitem__(self, idx):
        feats = torch.tensor(self.features[idx], dtype=torch.float32)
        feats = self._vz_filter(feats)

        return {
            'features':        feats,
            'label':           torch.tensor(self.labels[idx], dtype=torch.long),
            'pt_jet':          torch.tensor(self.pt_jets[idx], dtype=torch.float32),
            'eta_jet':         torch.tensor(self.eta_jets[idx], dtype=torch.float32),
            'phi_jet':         torch.tensor(self.phi_jets[idx], dtype=torch.float32),
            'pt_genjet':       torch.tensor(self.pt_genjets[idx], dtype=torch.float32),
            'eta_genjet':      torch.tensor(self.eta_genjets[idx], dtype=torch.float32),
            'phi_genjet':      torch.tensor(self.phi_genjets[idx], dtype=torch.float32),
            'file_idx':        torch.tensor(self.file_idx[idx], dtype=torch.int32),
            'event_idx':       torch.tensor(self.event_idx[idx], dtype=torch.int32),
            'jet_idx':         torch.tensor(self.jet_idx[idx], dtype=torch.int32),
            'status_genjet':   torch.tensor(self.genjet_status[idx], dtype=torch.float32),
            'genvtx':          torch.tensor(self.genvtx[idx], dtype=torch.float32),
            'charge_genjet':   torch.tensor(self.charge_genjets[idx], dtype=torch.float32)
        }

    def __del__(self):
        file = getattr(self, "file", None)
        if file is not None:
            try:
                if file.id.valid:
                    file.close()
            except Exception:
                pass






