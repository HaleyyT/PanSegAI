"""Fixed-horizon standard trainers with explicit, atomic segment checkpoints."""
import os
import random
from pathlib import Path
import numpy as np
import torch
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer


class BudgetTrainer(nnUNetTrainer):
    budget = 100

    def __init__(self, plans, configuration, fold, dataset_json, device=torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = self.budget
        self.save_every = 25
        self.experiment_identity = None
        self._resume_rng = None

    def save_checkpoint(self, filename):
        if self.disable_checkpointing or self.local_rank != 0:
            raise RuntimeError('Budget experiment requires single-device checkpointing')
        if not self.experiment_identity:
            raise RuntimeError('Experiment identity must be bound before saving')
        temporary = str(filename) + '.partial'
        super().save_checkpoint(temporary)
        checkpoint = torch.load(temporary, map_location='cpu', weights_only=False)
        checkpoint['budget_resume'] = {
            'schema': 1, 'budget': self.num_epochs,
            'experiment_identity': self.experiment_identity,
            'scheduler': self.lr_scheduler.state_dict(),
            'scheduler_horizon': self.lr_scheduler.max_steps,
            'rng': {'python': random.getstate(), 'numpy': np.random.get_state(),
                    'torch': torch.get_rng_state(),
                    'cuda': torch.cuda.get_rng_state_all() if self.device.type == 'cuda' else None},
            'augmentation_worker_state_restored': False,
        }
        torch.save(checkpoint, temporary)
        os.replace(temporary, filename)

    def load_checkpoint(self, filename):
        checkpoint = torch.load(str(filename), map_location='cpu', weights_only=False)
        meta = checkpoint.get('budget_resume', {})
        if (meta.get('schema') != 1 or meta.get('budget') != self.num_epochs
                or meta.get('scheduler_horizon') != self.num_epochs
                or meta.get('experiment_identity') != self.experiment_identity
                or checkpoint.get('trainer_name') != self.__class__.__name__):
            raise RuntimeError('Wrong experiment, trainer or learning-rate horizon')
        if not 0 < checkpoint['current_epoch'] <= self.num_epochs:
            raise RuntimeError('Invalid continuation epoch')
        # nnU-Net 2.8.1 accepts a filename; do not use its dict load path.
        super().load_checkpoint(str(filename))
        self.lr_scheduler.load_state_dict(meta['scheduler'])
        if self.lr_scheduler.max_steps != self.num_epochs:
            raise RuntimeError('Restored scheduler horizon mismatch')
        self._resume_rng = meta['rng']

    def on_train_start(self):
        if self._resume_rng is not None:
            # New workers get seeds derived from the saved main-process state.
            random.setstate(self._resume_rng['python'])
            np.random.set_state(self._resume_rng['numpy'])
            torch.set_rng_state(self._resume_rng['torch'])
        super().on_train_start()
        # Restore main-process RNG after constructing fresh augmentation workers.
        # Worker queues/states are not serialized: continuation is not bitwise.
        if self._resume_rng is not None:
            state = self._resume_rng
            random.setstate(state['python']); np.random.set_state(state['numpy'])
            torch.set_rng_state(state['torch'])
            if state['cuda'] is not None and self.device.type == 'cuda':
                torch.cuda.set_rng_state_all(state['cuda'])
            self._resume_rng = None

    def save_boundary(self):
        # Upstream saves current_epoch + 1; we are already between epochs.
        self.current_epoch -= 1
        try:
            self.save_checkpoint(str(Path(self.output_folder) / 'checkpoint_latest.pth'))
        finally:
            self.current_epoch += 1

    def train_until(self, stop_epoch):
        if not self.current_epoch < stop_epoch <= self.num_epochs:
            raise ValueError('Stop must be after current epoch and within fixed budget')
        self.on_train_start()
        finalized = False
        try:
            # Same upstream training/validation loop; budget is never shortened.
            for epoch in range(self.current_epoch, stop_epoch):
                if self.current_epoch != epoch:
                    raise RuntimeError('Epoch counter drift')
                self.on_epoch_start(); self.on_train_epoch_start()
                train_outputs = [self.train_step(next(self.dataloader_train))
                                 for _ in range(self.num_iterations_per_epoch)]
                self.on_train_epoch_end(train_outputs)
                with torch.no_grad():
                    self.on_validation_epoch_start()
                    val_outputs = [self.validation_step(next(self.dataloader_val))
                                   for _ in range(self.num_val_iterations_per_epoch)]
                    self.on_validation_epoch_end(val_outputs)
                self.on_epoch_end()
            if stop_epoch == self.num_epochs:
                self.on_train_end()
                finalized = True
            else:
                self.save_boundary()
        finally:
            if not finalized:
                for loader in (self.dataloader_train, self.dataloader_val):
                    if hasattr(loader, '_finish'):
                        loader._finish()


class nnUNetTrainer_PanSegAIBudget100(BudgetTrainer):
    budget = 100


class nnUNetTrainer_PanSegAIBudget200(BudgetTrainer):
    budget = 200
