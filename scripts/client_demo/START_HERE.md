# PanSegAI client demo — start here

Extract the entire archive to a local folder. Open a terminal in that folder.
Keep the model directory intact: its checkpoint, contract and validation inventory
are checked together. The included MSD Task07 pancreas_004 CT/reference are the
original verified fold-2 development holdout, not a locked final test case.

## 1. Choose your installation

Python 3.11 and internet access are needed for the first install. Choose either:

~~~bash
python3.11 setup_demo.py --runtime cpu
~~~

Or, on Linux with a compatible NVIDIA GPU and driver:

~~~bash
python3.11 setup_demo.py --runtime cuda
~~~

You can install both. They use separate .venv-cpu and .venv-cuda folders and the
same PanSegAI wheel/model. The CUDA environment also supports CPU execution.
macOS uses the CPU installer with native PyTorch; Mac/MPS still needs a native
rehearsal. Linux CPU has been tested. No driver changes are made by the installer.
The archive includes weights and sample data, but not downloaded dependencies;
it is not an offline installer. Allow several GB of disk for each environment.

## 2. Guided CLI

~~~bash
python3 run_demo.py --environment cpu --interactive
~~~

Use the arrow keys to select Run the bundled demo, then Use the bundled reference.
The studio sets the verified case identity automatically. Choose CPU or an available
GPU, augmentation and a new output folder, then review the run card before starting.
Choose my own CT volume for a path-completed custom upload.

After activating an environment, the direct command is:

~~~bash
pansegai studio --config pansegai.json
~~~

For GPU, switch to --environment cuda; the prompt still lets you choose cpu,
cuda, mps or auto as the execution device. Only available accelerators can run.
Ctrl+C cancels inference and its workers. Restart with another device or setting.
Previous successful runs are never overwritten.

## 3. Scripted CLI

~~~bash
python3 run_demo.py --environment cpu --input demo/image/pancreas_004.nii.gz --reference demo/reference/pancreas_004.nii.gz --case-id pancreas_004 --mode verified --device cpu --tta off --output-dir results/cpu-004
~~~

Switch --environment cuda --device cuda for GPU, or use --environment cuda
--device cpu to force CPU from the GPU-capable environment. Omit --reference in scripted mode, or select No reference in the studio,
for prediction-only measurements; comparison scores will be Not evaluated.
For a different eligible research CT use --mode general and a suitable case label.
Only 3D CT NIfTI in Hounsfield units is supported. General upload does not prove
that the model has never seen the case. Known locked cases remain protected.

## 4. Review the actual result

Open results/cpu-004/report/index.html in a browser after success. The CLI also
writes the binary mask, whole-volume metrics, run settings and hashes. Keep them
together. To print a saved result without new inference:

~~~bash
.venv-cpu/bin/pansegai inspect results/cpu-004
~~~

The label target is whole pancreas including tumour (0→0, 1→1, 2→1).
Original references are preserved. TTA off is faster but can change accuracy;
full augmentation is available with --tta on. All timings are machine/case-specific.
See CLI_GUIDE.md for measured evidence, output definitions and limitations.

The same installed wheel can serve the visual UI:

~~~bash
.venv-cpu/bin/pansegai serve-fold2 --model-bundle model --protocol-manifest manifest.csv --output-root web-results --device cpu --disable-tta --host 127.0.0.1 --port 8020
~~~

Use the CUDA environment executable and --device cuda for a GPU default.
The website Configure screen can select either available execution device per run.
Research demonstration only; not a clinical service.
