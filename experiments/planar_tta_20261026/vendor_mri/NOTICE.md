# Attribution and implementation scope

These experimental trainers inherit nnU-Net 2.8.1, maintained by MIC-DKFZ: https://github.com/MIC-DKFZ/nnUNet. Its Apache-2.0 license is reproduced in NNUNET_LICENSE. The segmented CT continuation harness and matched MRI input/evaluation harness originate in the existing PanSegAI development studies. Historical source/configuration anchors are retained for comparator identity.

This experiment does not install the earlier FS75 or SB05 sampling intervention. Training loaders and standard validation transforms remain inherited. The only new intervention is named precisely in protocol.json and implemented in team_trainers.py: replacement CE, or one image-only training transform. MRI mask flags and source labels are unchanged.

Sources for the conventional loss/augmentation ideas and all scientific limitations are recorded in the registered protocol and run guide. This package makes no clinical acceptance, demonstrated accuracy improvement or novel-algorithm claim. Exact executed source identity is the checksummed payload and saved notebook version, not merely the historical baseline Git ancestor.
