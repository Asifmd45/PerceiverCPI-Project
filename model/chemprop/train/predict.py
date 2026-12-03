from typing import List

import torch
from tqdm import tqdm

from chemprop.data import MoleculeDataLoader, MoleculeDataset, StandardScaler
from chemprop.features.esm2_cache import batch_esm2_embeddings, load_esm2_cache
from chemprop.models import InteractionModel
import numpy as np
from chemprop.args import TrainArgs

def predict(model: InteractionModel,
            data_loader: MoleculeDataLoader,
            args: TrainArgs,
            disable_progress_bar: bool = False,
            scaler: StandardScaler = None,
            tokenizer=None) -> List[List[float]]:
    """
    Makes predictions on a dataset using an ensemble of models.

    :param model: A :class:`~chemprop.models.model.InteractionModel`.
    :param data_loader: A :class:`~chemprop.data.data.MoleculeDataLoader`.
    :param disable_progress_bar: Whether to disable the progress bar.
    :param scaler: A :class:`~chemprop.features.scaler.StandardScaler` object fit on the training targets.
    :return: A list of lists of predictions. The outer list is molecules while the inner list is tasks.
    """
    model.eval()

    preds = []

    for batch in tqdm(data_loader, disable=disable_progress_bar, leave=False):
        # Prepare batch
        batch: MoleculeDataset
        mol_batch, features_batch, protein_sequence_batch, atom_descriptors_batch, atom_features_batch, bond_features_batch, add_feature = \
            batch.batch_graph(), batch.features(),batch.sequences(), batch.atom_descriptors(), batch.atom_features(), batch.bond_features(), batch.add_features()

        if getattr(args, 'protein_encoder', 'cnn') == 'esm2':
            esm2_cache, _ = load_esm2_cache(args.esm2_cache_dir, args.esm2_model, args.max_protein_len)
            sequence_tensor, prot_mask = batch_esm2_embeddings(protein_sequence_batch, esm2_cache, args.max_protein_len)
        else:
            dummy_array = [0]*args.sequence_length
            sequence_2_ar = [list(tokenizer.encode(list(t[0]))) + dummy_array for t in protein_sequence_batch]
            
            new_ar = []

            for arr in sequence_2_ar:
                while len(arr)>args.sequence_length:
                    arr.pop(len(arr)-1)
                new_ar.append(np.zeros(args.sequence_length)+np.array(arr))
            
            # convert list_sequence to tensor
            sequence_tensor = torch.LongTensor(new_ar)
            prot_mask = None
        add_feature = torch.Tensor(add_feature)

        # Make predictions
        with torch.no_grad():
            batch_preds  = model(mol_batch,sequence_tensor, add_feature, features_batch, atom_descriptors_batch, atom_features_batch, bond_features_batch, prot_mask=prot_mask)
        batch_preds = batch_preds.data.cpu().numpy()

        # Inverse scale if regression
        if scaler is not None:
            batch_preds = scaler.inverse_transform(batch_preds)

        # Collect vectors
        batch_preds = batch_preds.tolist()
        preds.extend(batch_preds)

    return preds
